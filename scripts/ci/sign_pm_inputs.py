"""Sign pinned on-demand Windows PM archives and publish them to R2."""
from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pm.artifact_mirror import (
    SIGNED_ARTIFACTS_SCHEMA,
    load_signed_artifacts,
    signed_mirror_url,
    signed_object_key,
)
from pm.downloader import _HttpsRedirectHandler, _https_context, _loopback
from pm.filesystem import durable_write_bytes
from scripts.ci.archive_inputs import Archive, InputPin, pinned_inputs
from scripts.releases import r2

SIGNED_PACKAGES = frozenset({
    "chromium",
    "hermes-asr",
    "llamacpp-cpu",
    "llamacpp-cuda",
    "llamacpp-hip",
    "llamacpp-vulkan",
    "whispercpp-cpu",
})
_PE_EXTENSIONS = frozenset({".exe", ".dll", ".pyd", ".node"})
_DETERMINISTIC_ZIP_TIME = (2026, 1, 1, 0, 0, 0)
_COPY_CHUNK = 1 << 20
_HEAD_TIMEOUT = 30.0
_SIGN_TIMEOUT = 1800


@dataclass(frozen=True)
class SyncResult:
    mapping: dict[str, str]
    signed: int
    reused: int
    pruned: int
    changed: bool


def signable_windows_pins(repo: Path) -> list[InputPin]:
    """Unique Windows ZIP pins for packages served from the signed R2 mirror."""
    lock = json.loads((repo / "pm/lock.json").read_text(encoding="utf-8-sig"))
    packages = lock.get("packages") if isinstance(lock, dict) else None
    if not isinstance(packages, dict):
        raise ValueError("Invalid PM lockfile")
    present = SIGNED_PACKAGES & packages.keys()
    if not present:
        return []
    seen: set[str] = set()
    selected: list[InputPin] = []
    for pin in sorted(pinned_inputs(repo, packages=set(present)), key=lambda p: (p.name, p.url)):
        _, _, row_target = pin.name.partition("@")
        if not row_target.startswith("win32-") or not pin.url.lower().endswith(".zip") or pin.sha256 in seen:
            continue
        seen.add(pin.sha256)
        selected.append(pin)
    return selected


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_COPY_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _is_pe(rel_path: str) -> bool:
    return PurePosixPath(rel_path).suffix.lower() in _PE_EXTENSIONS


def _validate_zip_member(name: str) -> PurePosixPath:
    if "\\" in name or name.startswith("/") or "\x00" in name:
        raise ValueError(f"Unsafe ZIP member path: {name!r}")
    member = PurePosixPath(name)
    parts = member.parts
    if not parts or any(part in ("", ".", "..") or ":" in part for part in parts):
        raise ValueError(f"Unsafe ZIP member path: {name!r}")
    return member


def _extract_zip_safe(archive: Path, dest: Path) -> None:
    root = dest.resolve()
    seen: set[str] = set()
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            mode = info.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise ValueError(f"Refusing symlink inside signed ZIP: {info.filename!r}")
            if info.is_dir():
                _validate_zip_member(info.filename.rstrip("/")) if info.filename.rstrip("/") else None
                continue
            member = _validate_zip_member(info.filename)
            rel = member.as_posix()
            if rel in seen:
                raise ValueError(f"Duplicate ZIP member: {rel!r}")
            seen.add(rel)
            out_path = (root / member).resolve()
            if not out_path.is_relative_to(root):
                raise ValueError(f"ZIP member escapes extraction root: {rel!r}")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, out_path.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=_COPY_CHUNK)


def _snapshot_tree(root: Path) -> tuple[list[str], dict[str, str]]:
    files: list[str] = []
    non_pe_hashes: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Unexpected symlink in extracted archive: {path.relative_to(root).as_posix()!r}")
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        files.append(rel)
        if not _is_pe(rel):
            non_pe_hashes[rel] = _file_sha256(path)
    return files, non_pe_hashes


def _pack_deterministic_zip(source: Path, files: list[str], dest: Path) -> str:
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as zf:
        for rel in files:
            path = source / rel
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Expected regular file when packing signed ZIP: {rel!r}")
            info = zipfile.ZipInfo(rel, date_time=_DETERMINISTIC_ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            size = path.stat().st_size
            info.file_size = size
            with zf.open(info, "w", force_zip64=size >= zipfile.ZIP64_LIMIT) as out, path.open("rb") as src:
                shutil.copyfileobj(src, out, length=_COPY_CHUNK)
    return _file_sha256(dest)


def _r2_signed_exists(archive: Archive, signed_sha: str) -> bool:
    key = signed_object_key(signed_sha)
    url = f"{archive.base}/{archive.bucket}/{r2.encode_key_path(key)}"
    try:
        head = r2.signed_request("HEAD", url, creds=archive.creds, now=r2.amz_timestamp())
    except r2.R2RequestError as exc:
        if exc.status == 404:
            return False
        raise
    length = head.header("content-length")
    return length is not None and int(length) > 0


def _default_signer(repo: Path) -> Callable[[Path], None]:
    node = shutil.which("node")
    if node is None:
        raise FileNotFoundError("node is required to run sign-pm-directory.mjs")
    script = repo / "apps/desktop/scripts/sign-pm-directory.mjs"

    def run(directory: Path) -> None:
        subprocess.run([node, str(script), str(directory)], cwd=repo, check=True, timeout=_SIGN_TIMEOUT)

    return run


def _sign_and_upload_one(pin: InputPin, archive: Archive, signer: Callable[[Path], None]) -> str:
    with tempfile.TemporaryDirectory(prefix="hermes-sign-pm-") as temporary:
        work = Path(temporary)
        upstream_zip = work / "upstream.zip"
        extracted = work / "extracted"
        signed_zip = work / "signed.zip"
        verified_zip = work / "verified.zip"

        archive.fetch(pin, upstream_zip)
        extracted.mkdir()
        _extract_zip_safe(upstream_zip, extracted)
        before_files, before_non_pe = _snapshot_tree(extracted)
        before_pe = {rel: _file_sha256(extracted / rel) for rel in before_files if _is_pe(rel)}
        if not before_pe:
            raise ValueError(f"{pin.name}: archive contains no signable PE binaries")

        signer(extracted)

        after_files, after_non_pe = _snapshot_tree(extracted)
        if after_files != before_files:
            raise ValueError(f"{pin.name}: signer changed the archive file list")
        if after_non_pe != before_non_pe:
            raise ValueError(f"{pin.name}: signer modified non-PE archive files")
        after_pe = {rel: _file_sha256(extracted / rel) for rel in after_files if _is_pe(rel)}
        if after_pe == before_pe:
            raise ValueError(f"{pin.name}: signer left every PE binary unchanged")

        signed_sha = _pack_deterministic_zip(extracted, after_files, signed_zip)
        if signed_sha == pin.sha256:
            raise ValueError(f"{pin.name}: signed archive digest matches unsigned upstream digest")
        size = signed_zip.stat().st_size
        key = signed_object_key(signed_sha)
        r2.put_object(
            archive.creds,
            archive.base,
            archive.bucket,
            key,
            str(signed_zip),
            r2.amz_timestamp(),
            "application/zip",
            conditions={"If-None-Match": "*"},
        )
        r2.download_object(
            archive.creds,
            archive.base,
            archive.bucket,
            key,
            verified_zip,
            r2.amz_timestamp(),
            expected_size=size,
            expected_sha256=signed_sha,
        )
        return signed_sha


def sync_signed_artifacts(
    repo: Path,
    *,
    archive: Archive,
    signer: Callable[[Path], None] | None = None,
    manifest_path: Path | None = None,
    force: bool = False,
) -> SyncResult:
    source_manifest = repo / "pm/signed-artifacts.json" if manifest_path is None else manifest_path
    existing = load_signed_artifacts(source_manifest)
    pins = signable_windows_pins(repo)
    active = {pin.sha256 for pin in pins}
    pruned = sum(1 for sha in existing if sha not in active)
    run_signer = _default_signer(repo) if signer is None else signer

    updated: dict[str, str] = {}
    signed = 0
    reused = 0
    for pin in pins:
        current = existing.get(pin.sha256)
        if not force and current is not None and _r2_signed_exists(archive, current):
            updated[pin.sha256] = current
            reused += 1
            print(f"  {pin.name}: reused {signed_object_key(current)}", flush=True)
            continue
        new_sha = _sign_and_upload_one(pin, archive, run_signer)
        updated[pin.sha256] = new_sha
        signed += 1
        print(f"  {pin.name}: signed -> {signed_object_key(new_sha)}", flush=True)

    return SyncResult(
        mapping=updated,
        signed=signed,
        reused=reused,
        pruned=pruned,
        changed=updated != existing,
    )


def _head_public_object(url: str) -> str | None:
    if not (url.startswith("https://") or _loopback(url)):
        return f"refusing non-https signed mirror url: {url}"
    opener = urllib.request.build_opener(
        urllib.request.HTTPSHandler(context=_https_context()),
        _HttpsRedirectHandler(),
    )
    request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "hermes-pm/1.0"})
    try:
        with opener.open(request, timeout=_HEAD_TIMEOUT) as response:
            if response.status != 200:
                return f"HEAD {url} returned HTTP {response.status}"
            length = response.headers.get("Content-Length")
            if length is None or int(length) <= 0:
                return f"HEAD {url} reported missing or empty Content-Length"
    except (urllib.error.URLError, ValueError, OSError) as exc:
        return f"HEAD {url} failed: {exc}"
    return None


def check_signed_artifacts(
    repo: Path,
    *,
    manifest_path: Path | None = None,
    verify_public: bool = False,
) -> list[str]:
    source_manifest = repo / "pm/signed-artifacts.json" if manifest_path is None else manifest_path
    mapping = load_signed_artifacts(source_manifest)
    pins = signable_windows_pins(repo)
    problems: list[str] = []
    for pin in pins:
        signed_sha = mapping.get(pin.sha256)
        if signed_sha is None:
            problems.append(f"missing signed mapping for {pin.name} ({pin.sha256})")
            continue
        if verify_public:
            if error := _head_public_object(signed_mirror_url(signed_sha)):
                problems.append(f"{pin.name} ({signed_sha}): {error}")
    active = {pin.sha256 for pin in pins}
    for extra in sorted(set(mapping) - active):
        problems.append(f"stale signed mapping not in pm/lock.json ({extra})")
    return problems


def _render_manifest(mapping: dict[str, str]) -> bytes:
    payload = {"schema": SIGNED_ARTIFACTS_SCHEMA, "win32": dict(sorted(mapping.items()))}
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _write_github_output(path: Path, result: SyncResult) -> None:
    lines = [
        f"changed={'true' if result.changed else 'false'}",
        f"signed={result.signed}",
        f"reused={result.reused}",
        f"pruned={result.pruned}",
    ]
    with path.open("a", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> int:
    from pm import paths

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify every signable Windows ZIP has a signed entry")
    parser.add_argument("--manifest", type=Path, help="override pm/signed-artifacts.json input path")
    parser.add_argument("--verify-public", action="store_true", help="HEAD each mapped signed object on the public mirror")
    parser.add_argument("--output", type=Path, help="write the resulting manifest to this path instead of updating the repo")
    parser.add_argument("--github-output", type=Path, help="append changed/signed/reused/pruned outputs to this file")
    parser.add_argument("--force", action="store_true", help="re-sign even when a mapped object already exists in R2")
    args = parser.parse_args(argv)
    repo = paths.repo_root()

    if args.check:
        problems = check_signed_artifacts(repo, manifest_path=args.manifest, verify_public=args.verify_public)
        for problem in problems:
            print(problem, file=sys.stderr)
        return 1 if problems else 0

    result = sync_signed_artifacts(
        repo,
        archive=Archive(*r2.credentials()),
        manifest_path=args.manifest,
        force=args.force,
    )
    rendered = _render_manifest(result.mapping)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        durable_write_bytes(args.output, rendered)
    elif result.changed:
        durable_write_bytes(repo / "pm/signed-artifacts.json", rendered)
    if args.github_output is not None:
        _write_github_output(args.github_output, result)
    print(
        f"Signed {result.signed}, reused {result.reused}, pruned {result.pruned} "
        f"(changed={result.changed}).",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
