"""The agent Hermes Light downloads: full Desktop's Linux payload as one archive per canary.

The Linux build stages the archive beside its AppImage. Only once that build's feeds are admitted
does ``publish`` write the manifest Light reads (apps/desktop/electron/local-agent/release.ts), so
nobody installs an agent from a build whose smoke failed.
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
from pathlib import Path
import stat
import sys
import tarfile
import tempfile

from hermes_cli.update_channel import artifact_version, is_canary_tag, release_version
from scripts.releases import handoff, r2

ARCHES = ("x64", "arm64")
PAYLOAD = "agent-payload"
# Level 9 packs a 2.3 GB payload to about 0.64 GB in well under a minute on a build runner.
_ZSTD_LEVEL = 9


def manifest_name(arch: str) -> str:
    """What Light reads under ``releases/tag/<tag>/``."""
    return f"hermes-agent-linux-{arch}.json"


def _staged_name(arch: str) -> str:
    return f"staged-{manifest_name(arch)}"


def _archive_name(version: str, arch: str) -> str:
    return f"HermesAgent-{artifact_version(version)}-linux-{arch}.tar.zst"


def _disk_bytes(info: tarfile.TarInfo) -> int:
    """Whole 4 KiB blocks; ext4 also spends one on a directory and on a long symlink."""
    used = 1 if info.isdir() or (info.issym() and len(os.fsencode(info.linkname)) >= 60) else info.size
    return -(-used // 4096) * 4096


def _content_bytes(payload: Path) -> int:
    seen = {}
    for folder, _dirs, files in os.walk(payload):
        for name in files:
            found = os.lstat(os.path.join(folder, name))
            if stat.S_ISREG(found.st_mode):
                seen[found.st_dev, found.st_ino] = found.st_size
    return sum(seen.values())


def _write_archive(payload: Path, archive: Path) -> int:
    """Pack *payload* and return the disk space unpacking it takes."""
    from compression import zstd  # 3.14+, which builds run on; publishing never packs.

    param = zstd.CompressionParameter
    options = {param.compression_level: _ZSTD_LEVEL, param.nb_workers: min(os.cpu_count() or 1, 16)}
    unpacked = packed = 0

    def owned_by_nobody(info: tarfile.TarInfo) -> tarfile.TarInfo:
        nonlocal unpacked, packed
        unpacked += _disk_bytes(info)
        packed += info.size
        info.uid = info.gid = 0
        info.uname = info.gname = ""
        return info

    with zstd.open(archive, "wb", options=options) as stream, tarfile.open(fileobj=stream, mode="w|") as tar:
        tar.add(payload, arcname=PAYLOAD, filter=owned_by_nobody)
    if packed != (expected := _content_bytes(payload)):
        raise ValueError(f"{archive.name} holds {packed} bytes of files but {payload} holds {expected}")
    return unpacked


def _canary_version(tag: str) -> str:
    version = release_version(tag)
    if not version or not is_canary_tag(tag):
        raise ValueError(f"The standalone agent is built for canaries only, not {tag!r}")
    return version


def pack(payload: Path, out: Path, *, tag: str, commit: str, arch: str) -> Path:
    """Write the archive and its manifest into *out*; returns the manifest's path."""
    version = _canary_version(tag)
    if payload.name != PAYLOAD or arch not in ARCHES:
        raise ValueError(f"Cannot pack {payload} for {arch!r}")
    built = json.loads((payload / "manifest.json").read_text(encoding="utf-8-sig"))
    stamp = json.loads((payload / built["repo"] / "install-stamp.json").read_text(encoding="utf-8-sig"))
    if built.get("target") != f"linux-{arch}" or stamp.get("tag") != tag or stamp.get("commit") != commit:
        raise ValueError(f"{payload} is not the linux-{arch} payload of {tag} at {commit}")
    out.mkdir(parents=True, exist_ok=True)
    archive = out / _archive_name(version, arch)
    unpacked = _write_archive(payload, archive)
    manifest = out / _staged_name(arch)
    manifest.write_text(json.dumps({
        "schema": 1, "tag": tag, "version": version, "commit": commit, "arch": arch,
        "file": archive.name, "size": archive.stat().st_size, "sha256": r2.file_sha256(archive),
        "unpackedSize": unpacked,
    }, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return manifest


def stage(payload: Path, out: Path, *, tag: str, archive: str, commit: str, arch: str) -> None:
    manifest = pack(payload, out, tag=tag, commit=commit, arch=arch)
    handoff.stage(archive, commit, f"agent-linux-{arch}", out,
                  [manifest.name, _archive_name(_canary_version(tag), arch)], keep_staged=True)


def _read(key: str) -> str | None:
    creds, base, bucket = r2.credentials()
    try:
        return r2.get_object(creds, base, bucket, key, r2.amz_timestamp())
    except r2.R2RequestError as error:
        if error.status == 404:
            return None
        raise


def _staged_manifest(tag: str, archive: str, commit: str, arch: str) -> str | None:
    """The staged manifest's text, once it agrees with the receipt that committed its archive."""
    name = f"agent-linux-{arch}"
    text = _read(r2.staging_key_for(archive, handoff.receipt_name(name)))
    if text is None:
        return None
    rows = {row["path"]: row for row in handoff.validate_receipt(json.loads(text), archive, commit, name)}
    with tempfile.TemporaryDirectory() as directory:
        handoff.fetch(archive, commit, [name], Path(directory), [_staged_name(arch)])
        body = (Path(directory) / _staged_name(arch)).read_text(encoding="utf-8-sig")
    manifest = json.loads(body)
    row = rows.get(_archive_name(_canary_version(tag), arch))
    if (row is None or manifest.get("file") != row["path"] or manifest.get("size") != row["size"]
            or manifest.get("sha256") != row["sha256"] or manifest.get("tag") != tag
            or manifest.get("commit") != commit or manifest.get("arch") != arch):
        raise ValueError(f"The staged {name} manifest disagrees with its receipt")
    unpacked = manifest.get("unpackedSize")
    if type(unpacked) is not int or unpacked <= 0:
        raise ValueError(f"The staged {name} manifest names no unpacked size")
    return body


def publish(tag: str, archive: str, commit: str) -> list[str]:
    """Offer each staged agent to Light. Call only after this canary's Linux feeds were admitted.

    A failure here costs Light this release's agent and never the feeds already published.
    """
    if archive != tag:
        print(f"::warning::{tag} is archived as {archive}; its agent was not published", file=sys.stderr)
        return []
    published = []
    for arch in ARCHES:
        try:
            body = _staged_manifest(tag, archive, commit, arch)
            if body is None:
                print(f"::warning::no linux-{arch} agent was staged for {tag}", file=sys.stderr)
                continue
            key = r2.staging_key_for(tag, manifest_name(arch))
            if _read(key) is None:
                creds, base, bucket = r2.credentials()
                r2.put_object(creds, base, bucket, key, body.encode("utf-8"), r2.amz_timestamp(),
                              "application/json", {"If-None-Match": "*"})
            published.append(key)
        except (OSError, ValueError, KeyError, RuntimeError, http.client.HTTPException, r2.R2RequestError) as error:
            print(f"::warning::the linux-{arch} agent for {tag} was not published: {error}", file=sys.stderr)
    return published


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["pack", "stage"])
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--archive", default="")
    parser.add_argument("--commit", required=True)
    parser.add_argument("--arch", choices=ARCHES, required=True)
    args = parser.parse_args(argv)
    if args.command == "pack":
        print(pack(args.payload, args.out, tag=args.tag, commit=args.commit, arch=args.arch))
    else:
        stage(args.payload, args.out, tag=args.tag, archive=args.archive or args.tag, commit=args.commit, arch=args.arch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
