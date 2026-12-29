"""Transfer immutable release files through R2 without publishing a feed."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fnmatch
import json
import os
import re
import tempfile
import threading
import time
from pathlib import Path, PurePosixPath

from scripts.releases import r2
from scripts.releases.semver import is_release_version

FETCH_MAX_WORKERS = 4
STAGE_HASH_WORKERS = 4
STAGE_UPLOAD_WORKERS = 2


class MissingReceipt(ValueError):
    """A missing receipt is incomplete work, not a corrupt receipt."""


def validate_identity(tag: str, commit: str, name: str) -> None:
    # Stable attempts stage and fetch under their attempt ref, so the receipt
    # identity admits rc.N-vX.Y.Z beside plain vX.Y.Z and canary.<stamp>-vX.Y.Z tags.
    # A commit claim (commit.<stamp>-vX.Y.Z) stages under its own claim archive too;
    # its version is no release version, which is why it never reaches a feed.
    from hermes_cli.update_channel import is_commit_tag, release_version
    from scripts.releases.versioning import parse_attempt_ref

    if (not isinstance(tag, str)
            or not (is_release_version(release_version(tag) or "") or parse_attempt_ref(tag)
                    or is_commit_tag(tag))
            or not re.fullmatch(r"[a-f0-9]{40}", commit or "")
            or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name or "")):
        raise ValueError("Invalid release handoff identity")


def validate_commit_identity(commit: str, name: str) -> None:
    """Identity for commit-only handoffs: no tag, an exact full SHA."""
    if (not r2.is_full_sha(commit)
            or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name or "")):
        raise ValueError("Invalid commit handoff identity")


def validate_receipt_files(receipt: dict) -> list[dict]:
    """Shared receipt-body rules: non-empty unique paths, int sizes, digests."""
    files = receipt.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError("No files in release handoff")
    seen = set()
    for row in files:
        if not isinstance(row, dict):
            raise ValueError("Invalid release file receipt")
        path = r2.relative_artifact_path(row.get("path"))
        if path.casefold() in seen:
            raise ValueError("Duplicate release artifact path")
        seen.add(path.casefold())
        if (type(row.get("size")) is not int or row["size"] < 0
                or not re.fullmatch(r"[a-f0-9]{64}", row.get("sha256", ""))):
            raise ValueError("Invalid release file size or digest")
    return files


def receipt_name(name: str) -> str:
    return f"handoff-{name}.json"


def validate_receipt(receipt: dict, tag: str, commit: str, name: str) -> list[dict]:
    validate_identity(tag, commit, name)
    if (not isinstance(receipt, dict) or receipt.get("schema") != 1
            or receipt.get("tag") != tag or receipt.get("commit") != commit or receipt.get("name") != name):
        raise ValueError("Release handoff identity mismatch")
    return validate_receipt_files(receipt)


def validate_commit_receipt(receipt: dict, commit: str, name: str) -> list[dict]:
    """Schema-2 receipts bind the files to a commit with no tag anywhere."""
    validate_commit_identity(commit, name)
    if (not isinstance(receipt, dict) or receipt.get("schema") != 2
            or receipt.get("commit") != commit or receipt.get("name") != name
            or "tag" in receipt):
        raise ValueError("Commit handoff identity mismatch")
    return validate_receipt_files(receipt)


def _select_files(root: Path, includes: list[str]) -> dict[str, Path]:
    """Shared stage selector: pattern matching, symlink/escape rejection."""
    root = root.resolve()
    selected = {}
    for pattern in includes:
        matched = [p for p in root.glob(pattern) if p.is_file()]
        if not matched:
            raise ValueError(f"No files match release handoff pattern: {pattern}")
        for file in matched:
            if file.is_symlink() or not file.resolve().is_relative_to(root):
                raise ValueError("Release artifact path escapes its build root")
            selected[file.relative_to(root).as_posix()] = file
    return selected


def _receipt_file_rows(selected: dict[str, Path]) -> list[dict]:
    items = sorted(selected.items())

    def _row(item: tuple[str, Path]) -> dict:
        path, file = item
        return {"path": r2.relative_artifact_path(path), "size": file.stat().st_size, "sha256": r2.file_sha256(file)}

    if len(items) <= 1:
        return [_row(item) for item in items]
    with ThreadPoolExecutor(max_workers=min(STAGE_HASH_WORKERS, len(items))) as pool:
        return list(pool.map(_row, items))


def channel_prefix(request: dict) -> str:
    """A channel build is an allocation, never a source SHA alias."""
    from hermes_cli.release_channels import build_prefix, validate_request
    return build_prefix(validate_request(request)["buildId"])


def validate_channel_receipt(receipt: dict, request: dict, name: str) -> list[dict]:
    channel_prefix(request)
    validate_commit_identity(request["commit"], name)
    if (not isinstance(receipt, dict) or receipt.get("schema") != 3
            or receipt.get("request") != request or receipt.get("commit") != request["commit"]
            or receipt.get("name") != name or "tag" in receipt):
        raise ValueError("Channel handoff request identity mismatch")
    return validate_receipt_files(receipt)


def _prefix(receipt: dict) -> str:
    if "request" in receipt:
        return channel_prefix(receipt["request"])
    return (r2.staging_key_for(receipt["tag"], "") if "tag" in receipt
            else r2.commit_prefix_for(receipt["commit"]))


def stage_channel_build(request: dict, name: str, root: Path, includes: list[str]) -> dict:
    channel_prefix(request)
    validate_commit_identity(request["commit"], name)
    selected = _select_files(root, includes)
    receipt = {"schema": 3, "request": request, "commit": request["commit"], "name": name,
               "files": _receipt_file_rows(selected)}
    validate_channel_receipt(receipt, request, name)
    return _stage(receipt, selected)


def read_channel_receipt(request: dict, name: str, *, public_base: str | None = None) -> dict:
    validate_commit_identity(request["commit"], name)
    key = channel_prefix(request) + receipt_name(name)
    try:
        if public_base is not None:
            receipt = r2.read_public_receipt(public_base, key)
        else:
            creds, base, bucket = r2.credentials()
            text = r2.get_object(creds, base, bucket, key, r2.amz_timestamp())
            if text is None:
                raise MissingReceipt(f"Missing channel handoff: {name}")
            receipt = json.loads(text)
    except r2.R2RequestError as err:
        if err.status == 404:
            raise MissingReceipt(f"Missing channel handoff: {name}") from err
        raise
    validate_channel_receipt(receipt, request, name)
    return receipt


def fetch_channel_build(request: dict, names: list[str], root: Path,
                        includes: list[str] | None = None, *, public_base: str | None = None) -> list[dict]:
    receipts = [read_channel_receipt(request, name, public_base=public_base) for name in names]
    return _fetch_receipts(receipts, root, includes, public_base=public_base)


def _committed_receipts(prefix: str) -> dict[str, dict]:
    """Every receipt already published under ``prefix``, by key: the archive's commit points."""
    creds, base, bucket = r2.credentials()
    committed = {}
    with r2.time_budget(300.0, per_request_timeout=30.0):
        keys = r2.list_objects(prefix, creds, base, bucket)["keys"]
    for key in keys:
        name = key[len(prefix):]
        if "/" in name or not (name.startswith("handoff-") and name.endswith(".json")):
            continue
        with r2.time_budget(120.0, per_request_timeout=30.0):
            text = r2.get_object(creds, base, bucket, key, r2.amz_timestamp())
        if text is not None:
            committed[name] = json.loads(text)
    return committed


def _stage(receipt: dict, selected: dict[str, Path], *, keep_staged: bool = False) -> dict:
    """Publish completion only after every artifact upload succeeds.

    The receipt is the commit point. Files no published receipt names are leftovers of an
    attempt that died before its receipt (a rebuild has different bytes), so they are replaced;
    files a published receipt names stay immutable. An identical published receipt is a
    finished stage and uploads nothing again."""
    prefix = _prefix(receipt)
    rows = receipt["files"]
    committed = _committed_receipts(prefix)
    own = committed.get(receipt_name(receipt["name"]))
    if own == receipt:
        print(f"handoff: {prefix}{receipt_name(receipt['name'])} already published with these bytes")
        return receipt
    if own is not None and keep_staged:
        validate_receipt(own, receipt["tag"], receipt["commit"], receipt["name"])
        print(f"handoff: {prefix}{receipt_name(receipt['name'])} already published; keeping its files")
        return own
    if own is not None:
        raise ValueError(f"Release handoff {prefix}{receipt_name(receipt['name'])} is already published "
                         "with different files; stage a new attempt instead")
    referenced = {row.get("path") for other in committed.values() for row in other.get("files") or []
                  if isinstance(row, dict)}
    # Only a tag or channel prefix has one stager at a time (one claim run, one build id). Two
    # commit builds of one SHA can stage the same prefix at once, where replacing a file
    # another stager is about to commit could leave its receipt naming other bytes.
    replaceable = "tag" in receipt or "request" in receipt

    def _put_row(row: dict) -> None:
        r2.put(tag=receipt.get("tag", ""), key=prefix + row["path"], file=str(selected[row["path"]]),
               key_is_full=True, immutable=not replaceable or row["path"] in referenced)

    if len(rows) <= 1:
        for row in rows:
            _put_row(row)
    else:
        with ThreadPoolExecutor(max_workers=min(STAGE_UPLOAD_WORKERS, len(rows))) as pool:
            futures = [pool.submit(_put_row, row) for row in rows]
            for future in futures:
                future.result()
    with tempfile.TemporaryDirectory() as directory:
        file = Path(directory) / receipt_name(receipt["name"])
        file.write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        r2.put(tag=receipt.get("tag", ""), key=prefix + file.name,
               file=str(file), key_is_full=True, immutable=True)
    return receipt


def stage(tag: str, commit: str, name: str, root: Path, includes: list[str], *, keep_staged: bool = False) -> dict:
    """Stage tagged artifacts. ``keep_staged`` keeps what an earlier run of the claim staged as
    ``name``: a retried diagnostic build has other bytes, and only its smoke needs to run again."""
    validate_identity(tag, commit, name)
    selected = _select_files(root, includes)
    receipt = {"schema": 1, "tag": tag, "commit": commit, "name": name,
               "files": _receipt_file_rows(selected)}
    validate_receipt(receipt, tag, commit, name)
    return _stage(receipt, selected, keep_staged=keep_staged)


def stage_commit_build(commit: str, name: str, root: Path, includes: list[str]) -> dict:
    """Stage tagless artifacts. Identical retries pass; different bytes fail."""
    validate_commit_identity(commit, name)
    selected = _select_files(root, includes)
    receipt = {"schema": 2, "commit": commit, "name": name,
               "files": _receipt_file_rows(selected)}
    validate_commit_receipt(receipt, commit, name)
    return _stage(receipt, selected)


def read_receipt(tag: str, commit: str, name: str, *, public_base: str | None = None) -> dict:
    validate_identity(tag, commit, name)
    key = r2.staging_key_for(tag, receipt_name(name))
    if public_base is not None:
        receipt = r2.read_public_receipt(public_base, key)
    else:
        creds, base, bucket = r2.credentials()
        text = r2.get_object(creds, base, bucket, key, r2.amz_timestamp())
        if text is None:
            raise ValueError(f"Missing release handoff: {name}")
        receipt = json.loads(text)
    validate_receipt(receipt, tag, commit, name)
    return receipt


def read_commit_receipt(commit: str, name: str, *, public_base: str | None = None) -> dict:
    validate_commit_identity(commit, name)
    key = r2.commit_key_for(commit, receipt_name(name))
    try:
        if public_base is not None:
            receipt = r2.read_public_receipt(public_base, key)
        else:
            creds, base, bucket = r2.credentials()
            text = r2.get_object(creds, base, bucket, key, r2.amz_timestamp())
            if text is None:
                raise MissingReceipt(f"Missing commit handoff: {name}")
            receipt = json.loads(text)
    except r2.R2RequestError as err:
        if err.status == 404:
            raise MissingReceipt(f"Missing commit handoff: {name}") from err
        raise
    validate_commit_receipt(receipt, commit, name)
    return receipt


def fetch(tag: str, commit: str, names: list[str], root: Path,
          includes: list[str] | None = None, *, public_base: str | None = None,
          require_files: bool = True) -> list[dict]:
    receipts = [read_receipt(tag, commit, name, public_base=public_base) for name in names]
    return _fetch_receipts(receipts, root, includes, public_base=public_base,
                           require_files=require_files)


def fetch_commit_build(commit: str, names: list[str], root: Path,
                       includes: list[str] | None = None, *, public_base: str | None = None) -> list[dict]:
    """Fetch commit artifacts through the shared receipt-bound transport."""
    receipts = [read_commit_receipt(commit, name, public_base=public_base) for name in names]
    return _fetch_receipts(receipts, root, includes, public_base=public_base)


def _download_receipt_file(
    number: int,
    total_files: int,
    row: dict,
    key: str,
    root: Path,
    credentials: tuple[dict[str, str], str, str] | None,
    public_base: str | None,
) -> None:
    from scripts.releases.progress import log

    size_mb = row["size"] / 1e6
    log(f"  [{number}/{total_files}] {key} ({size_mb:.0f} MB)")
    started = time.monotonic()
    try:
        if credentials is not None:
            creds, base, bucket = credentials
            r2.download_object(
                creds, base, bucket, key, root / row["path"], r2.amz_timestamp(),
                expected_size=row["size"], expected_sha256=row["sha256"], ranged=True,
            )
        else:
            assert public_base is not None
            r2.download_public_object(
                public_base, key, root / row["path"],
                expected_size=row["size"], expected_sha256=row["sha256"], ranged=True,
            )
    except r2._DownloadCancelled:
        raise
    except BaseException as exc:
        elapsed = time.monotonic() - started
        log(f"  ✗ [{number}/{total_files}] {key} failed after {elapsed:.1f}s: {type(exc).__name__}: {exc}")
        raise
    elapsed = max(time.monotonic() - started, 1e-6)
    log(f"  ✓ [{number}/{total_files}] {key} ({size_mb:.0f} MB in {elapsed:.1f}s, {size_mb / elapsed:.1f} MB/s)")


def _fetch_selected_files(
    items: list[tuple[dict, str]],
    root: Path,
    credentials: tuple[dict[str, str], str, str] | None,
    public_base: str | None,
    *,
    max_workers: int = FETCH_MAX_WORKERS,
) -> None:
    from scripts.releases import r2_multipart

    total_files = len(items)
    if total_files == 0:
        return
    if total_files == 1 or max_workers <= 1:
        for number, (row, key) in enumerate(items, start=1):
            _download_receipt_file(number, total_files, row, key, root, credentials, public_base)
        return

    parent_budget = r2._ACTIVE_BUDGET.get()
    parent_cancels = r2._ACTIVE_CANCELS.get()
    batch_cancel = threading.Event()

    def run_one(number: int, row: dict, key: str) -> None:
        budget_token = r2._ACTIVE_BUDGET.set(parent_budget)
        cancel_token = r2._ACTIVE_CANCELS.set((*parent_cancels, batch_cancel))
        try:
            if r2._is_cancelled():
                raise r2._DownloadCancelled()
            _download_receipt_file(number, total_files, row, key, root, credentials, public_base)
        finally:
            r2._ACTIVE_CANCELS.reset(cancel_token)
            r2._ACTIVE_BUDGET.reset(budget_token)

    pool = ThreadPoolExecutor(max_workers=min(max_workers, total_files))
    first_cancel: r2._DownloadCancelled | None = None
    try:
        futures = [
            pool.submit(run_one, number, row, key)
            for number, (row, key) in enumerate(items, start=1)
        ]
        for future in as_completed(futures):
            try:
                future.result()
            except r2._DownloadCancelled as exc:
                if first_cancel is None:
                    first_cancel = exc
        if first_cancel is not None:
            raise first_cancel
    except BaseException:
        batch_cancel.set()
        r2_multipart.wake_slots()
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)


def _fetch_receipts(receipts: list[dict], root: Path,
                    includes: list[str] | None = None, *, public_base: str | None = None,
                    require_files: bool = True) -> list[dict]:
    """Download exact receipt-bound bytes before writing local receipt copies."""
    root = root.resolve()
    selected = {}
    for receipt in receipts:
        prefix = _prefix(receipt)
        for row in receipt["files"]:
            if includes and not any(fnmatch.fnmatchcase(row["path"], pattern) for pattern in includes):
                continue
            item = row, prefix + row["path"]
            prior = selected.get(row["path"].casefold())
            if prior is not None and prior != item:
                raise ValueError("Conflicting release file receipts")
            target = root / PurePosixPath(row["path"])
            if not target.resolve().is_relative_to(root):
                raise ValueError("Release artifact path escapes its download root")
            selected[row["path"].casefold()] = item
    if not selected and require_files:
        raise ValueError("No files selected from release handoff")
    root.mkdir(parents=True, exist_ok=True)
    credentials = r2.credentials() if public_base is None else None
    from scripts.releases.progress import log

    total = sum(row["size"] for row, _key in selected.values())
    log(f"Downloading {len(selected)} receipt-bound files ({total / 1e9:.1f} GB)")
    started = time.monotonic()
    _fetch_selected_files(list(selected.values()), root, credentials, public_base)
    if selected:
        elapsed = max(time.monotonic() - started, 1e-6)
        log(f"Downloaded {len(selected)} receipt-bound files ({total / 1e9:.1f} GB in {elapsed:.1f}s, {total / 1e6 / elapsed:.1f} MB/s)")
    for receipt in receipts:
        (root / receipt_name(receipt["name"])).write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return receipts


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["stage", "fetch"])
    parser.add_argument("--tag", default=os.environ.get("HERMES_PAYLOAD_TAG") or os.environ.get("RELEASE_TAG"), required=False)
    # Explicit only: a commit claim's legs export HERMES_BUILD_COMMIT (its Commit<sha7> identity)
    # beside the claim tag, and stage under the claim archive like every candidate.
    parser.add_argument("--commit-build", default=None,
                        help="Commit-only mode: stage/fetch under releases/commit/<sha>/ "
                             "with schema-2 receipts (no tag; exact full SHA required)")
    parser.add_argument("--channel-request", type=Path, help="Pinned admitted channel request JSON")
    parser.add_argument("--commit", default=None,
                        help="Artifact commit. Must equal --commit-build when both are supplied.")
    parser.add_argument("--name", action="append", required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--include", action="append")
    parser.add_argument("--keep-staged", action="store_true",
                        help="Stage only: keep the files this tag and name already staged instead of refusing new bytes")
    parser.add_argument("--public-base", help="Fetch from the public archive without R2 credentials")
    args = parser.parse_args(argv)
    if args.public_base is not None and args.command != 'fetch':
        parser.error('--public-base is only supported for fetch')
    if args.keep_staged and (args.command != 'stage' or args.channel_request or args.commit_build):
        parser.error('--keep-staged is only supported for staging a tag')
    if args.channel_request:
        request = json.loads(args.channel_request.read_text(encoding="utf-8-sig"))
        # One-dispatch runs export HERMES_PAYLOAD_TAG/HERMES_BUILD_COMMIT to
        # every leg, and argparse defaults pick them up even when the leg's
        # explicit args name only --channel-request. A commit equal to the
        # request's own is provenance, not selection; only a genuinely
        # different commit (or any tag) is an override attempt.
        if args.tag or (args.commit_build and args.commit_build != request.get("commit")) \
                or (args.commit and args.commit != request.get("commit")):
            parser.error("Channel requests cannot select a tag or another commit")
        if args.command == "stage":
            if len(args.name) != 1 or not args.include:
                parser.error("stage needs one name and at least one include pattern")
            stage_channel_build(request, args.name[0], args.root, args.include)
        else:
            fetch_channel_build(request, args.name, args.root, args.include, public_base=args.public_base)
        return
    if args.commit_build:
        if args.tag:
            parser.error("--commit-build and --tag are mutually exclusive")
        if args.commit and args.commit != args.commit_build:
            parser.error("--commit must equal --commit-build (they name the same commit)")
        commit = args.commit_build
        if args.command == "stage":
            if len(args.name) != 1 or not args.include:
                parser.error("stage needs one name and at least one include pattern")
            stage_commit_build(commit, args.name[0], args.root, args.include)
        else:
            fetch_commit_build(commit, args.name, args.root, args.include, public_base=args.public_base)
        return
    if args.command == "stage":
        if len(args.name) != 1 or not args.include:
            parser.error("stage needs one name and at least one include pattern")
        stage(args.tag, args.commit, args.name[0], args.root, args.include, keep_staged=args.keep_staged)
    else:
        fetch(args.tag, args.commit, args.name, args.root, args.include, public_base=args.public_base)


if __name__ == "__main__":
    main()
