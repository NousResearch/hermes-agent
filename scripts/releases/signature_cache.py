"""Sync verified payload signature caches with R2 across release builds.

Blacksmith's shared runner cache evicts large multi-hundred-MB signature caches
within hours when PR CI churns the cache pool. Keeping verified, content-addressed
signed payload entries under ``ci-cache/signatures/v1/<target>/<policy>/<key>/``
in R2 gives Windows and macOS release legs a durable L2 cache behind L1
``actions/cache``:

- ``restore`` only reads production ``ci-cache/``; every restored binary is
  still verified by ``signtool verify /pa`` + PE content hash (Windows) or
  ``codesign --verify`` + TeamIdentifier (macOS) before use.
- ``save`` uploads only newly signed entries missing from R2 using immutable
  ``If-None-Match: *`` puts. Disposable runs never write to the shared cache.

Both steps get the production R2 credentials, which can write, so the release
workflow runs them only on trusted release and candidate tag builds. Commit,
channel and disposable builds keep their read-only L1 cache.

Each R2 entry is one object, the signed binary: a put lands whole, so an
interrupted save leaves the complete entry or nothing. Windows' local
``receipt.json`` only records the signed bytes' hash, so restore writes it from
the downloaded bytes rather than storing a second object that an interrupted
save and a later re-sign could leave naming other bytes.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
from urllib.parse import urlparse

from scripts.releases import r2
from scripts.releases.r2_scope import R2Scope

CACHE_PREFIX = "ci-cache/signatures/v1"
_TARGET_RE = re.compile(r"^(?:win32|darwin)-[a-z0-9]+$")
_SHA256_RE = re.compile(r"^[a-f0-9]{64}$")
# A local entry's files (what payload-sign-cache.mjs and mac-sign-cache.mjs read).
_REQUIRED_FILES: dict[str, tuple[str, ...]] = {
    "win32": ("signed.exe", "receipt.json"),
    "darwin": ("signed",),
}
# The one R2 object per entry.
_REMOTE_FILES: dict[str, str] = {"win32": "signed.exe", "darwin": "signed"}
_R2_ENV_VARS = (
    "CLOUDFLARE_R2_ACCOUNT_ID",
    "CLOUDFLARE_R2_ACCESS_KEY_ID",
    "CLOUDFLARE_R2_SECRET_ACCESS_KEY",
    "CLOUDFLARE_R2_BUCKET",
)


@dataclass(frozen=True)
class CacheStats:
    target: str
    remote_entries: int = 0
    local_entries: int = 0
    transferred: int = 0
    skipped: int = 0
    bytes_transferred: int = 0


def _platform(target: str) -> str:
    if not isinstance(target, str) or not _TARGET_RE.fullmatch(target):
        raise ValueError(f"Unsupported signature cache target: {target!r}")
    return target.split("-", 1)[0]


def required_files_for_target(target: str) -> tuple[str, ...]:
    return _REQUIRED_FILES[_platform(target)]


def target_prefix(target: str) -> str:
    required_files_for_target(target)
    return f"{CACHE_PREFIX}/{target}/"


def _production_credentials() -> tuple[dict[str, str], str, str] | None:
    if any(not os.environ.get(name) for name in _R2_ENV_VARS):
        return None
    creds = {
        "access_key_id": os.environ["CLOUDFLARE_R2_ACCESS_KEY_ID"],
        "secret_key": os.environ["CLOUDFLARE_R2_SECRET_ACCESS_KEY"],
    }
    base = r2.s3_endpoint(os.environ["CLOUDFLARE_R2_ACCOUNT_ID"])
    bucket = os.environ["CLOUDFLARE_R2_BUCKET"]
    return creds, base, bucket


def _list_production_keys(creds: dict[str, str], base: str, bucket: str, prefix: str) -> list[str]:
    scope = R2Scope()
    keys: list[str] = []
    token: str | None = None
    while True:
        params: dict[str, str] = {"list-type": "2", "max-keys": "1000", "prefix": prefix}
        if token:
            params["continuation-token"] = token
        url = f"{scope.bucket_url(base, bucket)}?{r2.canonical_query(params)}"
        response = r2.signed_request("GET", url, creds=creds, now=r2.amz_timestamp())
        parsed = r2.parse_list_xml(response.text())
        keys.extend(parsed["keys"])
        if not parsed["truncated"] or not parsed["nextToken"]:
            break
        token = parsed["nextToken"]
    return keys


def _remote_entries(keys: list[str], prefix: str, remote_file: str) -> set[tuple[str, str]]:
    entries: set[tuple[str, str]] = set()
    for key in keys:
        if not key.startswith(prefix):
            continue
        parts = key[len(prefix):].split("/")
        if len(parts) != 3:
            continue
        policy, entry_key, filename = parts
        if _SHA256_RE.fullmatch(policy) and _SHA256_RE.fullmatch(entry_key) and filename == remote_file:
            entries.add((policy, entry_key))
    return entries


def _scan_local_entries(root: Path, required: tuple[str, ...]) -> list[tuple[str, str, Path]]:
    if not root.is_dir():
        return []
    resolved_root = root.resolve()
    entries: list[tuple[str, str, Path]] = []
    for policy_dir in sorted(root.iterdir()):
        if policy_dir.is_symlink() or not policy_dir.is_dir() or not _SHA256_RE.fullmatch(policy_dir.name):
            continue
        for entry_dir in sorted(policy_dir.iterdir()):
            if entry_dir.is_symlink() or not entry_dir.is_dir() or not _SHA256_RE.fullmatch(entry_dir.name):
                continue
            if not entry_dir.resolve().is_relative_to(resolved_root):
                continue
            files = [entry_dir / name for name in required]
            if all(not f.is_symlink() and f.is_file() and f.stat().st_size > 0 for f in files):
                entries.append((policy_dir.name, entry_dir.name, entry_dir))
    return entries


def _has_local_entry(root: Path, policy: str, entry_key: str, required: tuple[str, ...]) -> bool:
    entry_dir = root / policy / entry_key
    if entry_dir.is_symlink() or not entry_dir.is_dir():
        return False
    return all(
        not (entry_dir / name).is_symlink()
        and (entry_dir / name).is_file()
        and (entry_dir / name).stat().st_size > 0
        for name in required
    )


def _stream_get_to_file(creds: dict[str, str], base: str, bucket: str, key: str, dest: Path) -> int:
    url = R2Scope().object_url(base, bucket, key)
    parsed = urlparse(url)
    last_error: Exception | None = None
    for attempt in range(3):
        conn = r2._connection(url, timeout=r2._effective_timeout(120.0))
        try:
            headers = r2.r2_headers("GET", parsed.netloc, parsed.path, "", r2.EMPTY_SHA, r2.amz_timestamp(), creds)
            conn.request("GET", parsed.path, headers=headers)
            resp = conn.getresponse()
            if resp.status >= 400:
                body = resp.read(4096).decode("utf-8", errors="replace")
                raise r2.R2RequestError("GET", key, resp.status, body)
            expected_len_hdr = resp.getheader("Content-Length")
            expected_len = int(expected_len_hdr) if expected_len_hdr and expected_len_hdr.isdigit() else None
            written = 0
            with dest.open("wb") as out:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    out.write(chunk)
                    written += len(chunk)
            if expected_len is not None and written != expected_len:
                raise r2.R2RequestError("GET", key, 502, f"truncated body ({written} != {expected_len})")
            if written == 0:
                raise r2.R2RequestError("GET", key, 502, "empty signature cache object")
            return written
        except (r2.R2RequestError, OSError, http.client.HTTPException) as err:
            last_error = err
            retryable = not isinstance(err, r2.R2RequestError) or err.status in r2._RETRYABLE_STATUSES or err.status == 502
            if retryable and attempt < 2:
                r2._retry_sleep(float(attempt + 1))
                continue
            raise
        finally:
            conn.close()
    raise last_error if last_error else r2.R2RequestError("GET", key, 0)


def _download_entry(
    creds: dict[str, str],
    base: str,
    bucket: str,
    prefix: str,
    root: Path,
    policy: str,
    entry_key: str,
    platform: str,
) -> int:
    policy_dir = root / policy
    policy_dir.mkdir(parents=True, exist_ok=True)
    entry_dir = policy_dir / entry_key
    tmp_dir = Path(tempfile.mkdtemp(prefix=".r2tmp-", dir=policy_dir))
    remote_file = _REMOTE_FILES[platform]
    try:
        signed = tmp_dir / remote_file
        total = _stream_get_to_file(creds, base, bucket, f"{prefix}{policy}/{entry_key}/{remote_file}", signed)
        if platform == "win32":
            with signed.open("rb") as fh:
                signed_hash = hashlib.file_digest(fh, "sha256").hexdigest()
            # payload-sign-cache.mjs writes the same receipt beside a binary it signs.
            (tmp_dir / "receipt.json").write_text(
                json.dumps({"signedHash": signed_hash}, separators=(",", ":")), encoding="utf-8"
            )
        try:
            os.replace(tmp_dir, entry_dir)
        except OSError:
            if not _has_local_entry(root, policy, entry_key, _REQUIRED_FILES[platform]):
                raise
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return total


def restore_cache(
    target: str,
    directory: Path,
    *,
    concurrency: int = 16,
    creds: dict[str, str] | None = None,
    base: str | None = None,
    bucket: str | None = None,
) -> CacheStats:
    platform = _platform(target)
    required = _REQUIRED_FILES[platform]
    prefix = target_prefix(target)
    if creds is None:
        resolved = _production_credentials()
        if resolved is None:
            return CacheStats(target=target)
        creds, base, bucket = resolved
    assert creds is not None and base is not None and bucket is not None

    remote_keys = _list_production_keys(creds, base, bucket, prefix)
    remote = sorted(_remote_entries(remote_keys, prefix, _REMOTE_FILES[platform]))

    directory.mkdir(parents=True, exist_ok=True)
    missing = [
        (policy, entry_key)
        for policy, entry_key in remote
        if not _has_local_entry(directory, policy, entry_key, required)
    ]
    skipped = len(remote) - len(missing)
    bytes_transferred = 0
    if missing:
        workers = max(1, min(concurrency, len(missing)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(_download_entry, creds, base, bucket, prefix, directory, policy, entry_key, platform)
                for policy, entry_key in missing
            ]
            for fut in as_completed(futures):
                bytes_transferred += fut.result()

    return CacheStats(
        target=target,
        remote_entries=len(remote),
        local_entries=skipped + len(missing),
        transferred=len(missing),
        skipped=skipped,
        bytes_transferred=bytes_transferred,
    )


def _upload_entry(
    creds: dict[str, str],
    base: str,
    bucket: str,
    prefix: str,
    policy: str,
    entry_key: str,
    signed: Path,
) -> int:
    try:
        r2.put_object(
            creds,
            base,
            bucket,
            f"{prefix}{policy}/{entry_key}/{signed.name}",
            str(signed),
            r2.amz_timestamp(),
            "application/octet-stream",
            {"If-None-Match": "*"},
        )
    except ValueError:
        # After a listing succeeded outside a disposable run, put_object's only ValueError
        # is a lost If-None-Match race: a concurrent build stored this entry after our
        # listing, its signature with another timestamp. The cache has the entry.
        return 0
    return signed.stat().st_size


def save_cache(
    target: str,
    directory: Path,
    *,
    concurrency: int = 8,
    creds: dict[str, str] | None = None,
    base: str | None = None,
    bucket: str | None = None,
) -> CacheStats:
    platform = _platform(target)
    prefix = target_prefix(target)
    if os.environ.get("R2_DISPOSABLE_RUN"):
        raise ValueError("Refusing to write shared R2 signature cache during a disposable run")
    local_entries = _scan_local_entries(directory, _REQUIRED_FILES[platform])
    if not local_entries:
        return CacheStats(target=target)
    if creds is None:
        resolved = _production_credentials()
        if resolved is None:
            return CacheStats(target=target, local_entries=len(local_entries))
        creds, base, bucket = resolved
    assert creds is not None and base is not None and bucket is not None

    remote_file = _REMOTE_FILES[platform]
    remote = _remote_entries(_list_production_keys(creds, base, bucket, prefix), prefix, remote_file)
    to_upload = [
        (policy, entry_key, entry_dir / remote_file)
        for policy, entry_key, entry_dir in local_entries
        if (policy, entry_key) not in remote
    ]

    skipped = len(local_entries) - len(to_upload)
    bytes_transferred = 0
    if to_upload:
        workers = max(1, min(concurrency, len(to_upload)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(_upload_entry, creds, base, bucket, prefix, policy, entry_key, signed)
                for policy, entry_key, signed in to_upload
            ]
            for fut in as_completed(futures):
                bytes_transferred += fut.result()

    return CacheStats(
        target=target,
        remote_entries=len(remote),
        local_entries=len(local_entries),
        transferred=len(to_upload),
        skipped=skipped,
        bytes_transferred=bytes_transferred,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, default_conc in (("restore", 16), ("save", 8)):
        cmd = sub.add_parser(name)
        cmd.add_argument("--target", required=True)
        cmd.add_argument("--dir", required=True, type=Path)
        cmd.add_argument("--concurrency", type=int, default=default_conc)
        cmd.add_argument("--best-effort", action="store_true")
    args = parser.parse_args(argv)

    required_files_for_target(args.target)
    if args.command == "save" and os.environ.get("R2_DISPOSABLE_RUN"):
        print("signature cache save: skipped in disposable run")
        return 0
    if _production_credentials() is None:
        print(f"signature cache {args.command}: R2 credentials not configured; skipping")
        return 0

    try:
        if args.command == "restore":
            stats = restore_cache(args.target, args.dir, concurrency=args.concurrency)
            print(
                f"signature cache restore ({stats.target}): "
                f"{stats.transferred} downloaded ({stats.bytes_transferred / (1024 * 1024):.1f} MiB), "
                f"{stats.skipped} already local, {stats.remote_entries} in R2"
            )
        else:
            stats = save_cache(args.target, args.dir, concurrency=args.concurrency)
            print(
                f"signature cache save ({stats.target}): "
                f"{stats.transferred} uploaded ({stats.bytes_transferred / (1024 * 1024):.1f} MiB), "
                f"{stats.skipped} already in R2"
            )
    except (r2.R2RequestError, OSError, http.client.HTTPException) as exc:
        if args.best_effort:
            print(f"::warning::R2 signature cache {args.command} failed for {args.target}: {exc}")
            return 0
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
