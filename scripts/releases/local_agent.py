"""The agent Hermes Light downloads: full Desktop's payload as one archive per release and target.

Each native build stages the archive beside its packages, packed from what those packages carry: the
signed .app on macOS, the signed .msix on Windows. Only once the release is admitted does ``publish``
write the manifests Light reads (apps/desktop/electron/local-agent/release.ts), so nobody installs an
agent from a build whose smoke failed.
"""
from __future__ import annotations

import argparse
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
import hashlib
import http.client
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import tarfile
import tempfile
from urllib.parse import unquote
import zipfile

from hermes_cli.update_channel import artifact_version, is_commit_tag, release_version
from scripts.releases import handoff, r2
from scripts.releases.versioning import parse_attempt_ref

LINUX_TARGETS = ("linux-x64", "linux-arm64")
# Their full Desktop gates the release, so a published release's are good; Linux has its own smoke evidence.
GATED_TARGETS = ("darwin-arm64", "win32-x64", "win32-arm64")
TARGETS = (*LINUX_TARGETS, *GATED_TARGETS)
PAYLOAD = "agent-payload"
# Level 9 packs a 2.3 GB payload to about 0.64 GB in well under a minute on a build runner.
_ZSTD_LEVEL = 9


def manifest_name(target: str) -> str:
    """What Light reads under ``releases/tag/<tag>/``."""
    return f"hermes-agent-{target}.json"


def _staged_name(target: str) -> str:
    return f"staged-{manifest_name(target)}"


def _archive_name(version: str, target: str) -> str:
    return f"HermesAgent-{artifact_version(version)}-{target}.tar.zst"


def _disk_bytes(info: tarfile.TarInfo) -> int:
    """Whole 4 KiB blocks; ext4 also spends one on a directory and on a long symlink."""
    used = 1 if info.isdir() or (info.issym() and len(os.fsencode(info.linkname)) >= 60) else info.size
    return -(-used // 4096) * 4096


def _digest(stream) -> str:
    return hashlib.file_digest(stream, "sha256").hexdigest()


def _tree(payload: Path) -> dict[str, tuple]:
    """Every file, folder and link below *payload* with its content, mode and target."""
    found: dict[str, tuple] = {PAYLOAD: ("dir",)}
    for folder, dirs, files in os.walk(payload):
        for name in (*dirs, *files):
            path = Path(folder, name)
            key = f"{PAYLOAD}/{path.relative_to(payload).as_posix()}"
            mode = path.lstat().st_mode
            if stat.S_ISLNK(mode):
                found[key] = ("link", os.readlink(path))
            elif stat.S_ISDIR(mode):
                found[key] = ("dir",)
            else:
                with path.open("rb") as stream:
                    found[key] = ("file", stat.S_IMODE(mode), _digest(stream))
    return found


def _packed_tree(archive: Path) -> dict[str, tuple]:
    from compression import zstd

    found: dict[str, tuple] = {}
    with zstd.open(archive, "rb") as stream, tarfile.open(fileobj=stream, mode="r|") as tar:
        for info in tar:
            if info.issym():
                found[info.name] = ("link", info.linkname)
            elif info.isdir():
                found[info.name] = ("dir",)
            elif info.islnk():
                found[info.name] = found[info.linkname]
            else:
                content = tar.extractfile(info)
                assert content is not None
                found[info.name] = ("file", info.mode, _digest(content))
    return found


def _verify_archive(payload: Path, archive: Path) -> None:
    """Read the finished archive back: what Light unpacks is the payload the packages carry."""
    expected, packed = _tree(payload), _packed_tree(archive)
    if expected != packed:
        differ = sorted(key for key in expected.keys() | packed.keys() if expected.get(key) != packed.get(key))
        raise ValueError(f"{archive.name} differs from {payload} in {len(differ)} entries: {', '.join(differ[:5])}")


def _write_archive(payload: Path, archive: Path) -> int:
    """Pack *payload* and return the disk space unpacking it takes."""
    from compression import zstd  # 3.14+, which builds run on; publishing never packs.

    param = zstd.CompressionParameter
    options = {param.compression_level: _ZSTD_LEVEL, param.nb_workers: min(os.cpu_count() or 1, 16)}
    unpacked = 0

    def owned_by_nobody(info: tarfile.TarInfo) -> tarfile.TarInfo:
        nonlocal unpacked
        unpacked += _disk_bytes(info)
        info.uid = info.gid = 0
        info.uname = info.gname = ""
        return info

    with zstd.open(archive, "wb", options=options) as stream, tarfile.open(fileobj=stream, mode="w|") as tar:
        tar.add(payload, arcname=PAYLOAD, filter=owned_by_nobody)
    _verify_archive(payload, archive)
    return unpacked


def _version(tag: str) -> str:
    version = release_version(tag)
    if not version or is_commit_tag(tag):
        raise ValueError(f"The standalone agent is built for canary and stable releases only, not {tag!r}")
    return version


def _release_dir(tag: str, archive: str) -> str:
    """Where the archive is staged: the canary tag, or the attempt (``rc.N-vX.Y.Z``) of a stable one."""
    attempt = parse_attempt_ref(archive)
    if archive != tag and not (attempt and f"v{attempt[0]}" == tag):
        raise ValueError(f"{archive!r} is not an archive of {tag!r}")
    return archive


@contextmanager
def _opened(source: Path, work: Path) -> Iterator[Path]:
    """The payload folder in *source*: itself, or unpacked from the .msix that carries it."""
    from pm.filesystem import long_root

    if source.suffix != ".msix":
        yield long_root(source.absolute())
        return
    with tempfile.TemporaryDirectory(dir=work) as directory, zipfile.ZipFile(source) as package:
        into = long_root(Path(directory).absolute())
        for item in package.infolist():
            # makeappx percent-encodes names as OPC asks.
            prefix, found, inner = unquote(item.filename).partition(f"resources/{PAYLOAD}/")
            if not found or prefix not in ("", "app/") or item.is_dir():
                continue
            parts = inner.split("/")
            if ".." in parts or "" in parts:
                raise ValueError(f"{source.name} holds an unusable name: {item.filename}")
            to = into.joinpath(PAYLOAD, *parts)
            to.parent.mkdir(parents=True, exist_ok=True)
            with package.open(item) as content, to.open("wb") as file:
                shutil.copyfileobj(content, file, 1 << 20)
        yield into / PAYLOAD


def pack(source: Path, out: Path, *, tag: str, commit: str, target: str, archive: str = "") -> Path:
    """Write the archive of *source*'s payload and its manifest into *out*; returns the manifest's path."""
    version, directory = _version(tag), _release_dir(tag, archive or tag)
    if target not in TARGETS:
        raise ValueError(f"Cannot pack {source} for {target!r}")
    out.mkdir(parents=True, exist_ok=True)
    packed = out / _archive_name(version, target)
    with _opened(source, out) as payload:
        if payload.name != PAYLOAD:
            raise ValueError(f"{source} is not an {PAYLOAD} folder")
        built = json.loads((payload / "manifest.json").read_text(encoding="utf-8-sig"))
        stamp = json.loads((payload / built["repo"] / "install-stamp.json").read_text(encoding="utf-8-sig"))
        if built.get("target") != target or stamp.get("tag") != tag or stamp.get("commit") != commit:
            raise ValueError(f"{source} is not the {target} payload of {tag} at {commit}")
        unpacked = _write_archive(payload, packed)
    platform, arch = target.split("-")
    manifest = out / _staged_name(target)
    manifest.write_text(json.dumps({
        "schema": 1, "tag": tag, "version": version, "commit": commit, "platform": platform, "arch": arch,
        "archive": directory, "file": packed.name, "size": packed.stat().st_size, "sha256": r2.file_sha256(packed),
        "unpackedSize": unpacked,
    }, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return manifest


def stage(source: Path, out: Path, *, tag: str, archive: str, commit: str, target: str) -> None:
    manifest = pack(source, out, tag=tag, commit=commit, target=target, archive=archive)
    handoff.stage(archive, commit, f"agent-{target}", out,
                  [manifest.name, _archive_name(_version(tag), target)], keep_staged=True)


def _read(key: str) -> str | None:
    creds, base, bucket = r2.credentials()
    try:
        return r2.get_object(creds, base, bucket, key, r2.amz_timestamp())
    except r2.R2RequestError as error:
        if error.status == 404:
            return None
        raise


def _staged_manifest(tag: str, archive: str, commit: str, target: str) -> str | None:
    """The staged manifest's text, once it agrees with the receipt that committed its archive."""
    name = f"agent-{target}"
    text = _read(r2.staging_key_for(archive, handoff.receipt_name(name)))
    if text is None:
        return None
    rows = {row["path"]: row for row in handoff.validate_receipt(json.loads(text), archive, commit, name)}
    with tempfile.TemporaryDirectory() as directory:
        handoff.fetch(archive, commit, [name], Path(directory), [_staged_name(target)])
        body = (Path(directory) / _staged_name(target)).read_text(encoding="utf-8-sig")
    manifest = json.loads(body)
    row = rows.get(_archive_name(_version(tag), target))
    platform, arch = target.split("-")
    if row is None or any(manifest.get(key) != value for key, value in {
            "file": row["path"], "size": row["size"], "sha256": row["sha256"], "tag": tag, "commit": commit,
            "platform": platform, "arch": arch, "archive": archive}.items()):
        raise ValueError(f"The staged {name} manifest disagrees with its receipt")
    unpacked = manifest.get("unpackedSize")
    if type(unpacked) is not int or unpacked <= 0:
        raise ValueError(f"The staged {name} manifest names no unpacked size")
    return body


def publish(tag: str, archive: str, commit: str, targets: Iterable[str] = TARGETS) -> list[str]:
    """Offer each staged agent of *targets* to Light. Call only after full Desktop for them was admitted; calling
    again is safe.

    *archive* is where the builds staged their files: the canary tag, or a stable release's attempt ref.
    A failure here costs Light this release's agent and never the feeds already published.
    """
    published = []
    for target in targets:
        try:
            body = _staged_manifest(tag, _release_dir(tag, archive), commit, target)
            if body is None:
                print(f"::warning::no {target} agent was staged for {tag}", file=sys.stderr)
                continue
            key = r2.staging_key_for(tag, manifest_name(target))
            if _read(key) is None:
                creds, base, bucket = r2.credentials()
                r2.put_object(creds, base, bucket, key, body.encode("utf-8"), r2.amz_timestamp(),
                              "application/json", {"If-None-Match": "*"})
            published.append(key)
        except (OSError, ValueError, KeyError, RuntimeError, http.client.HTTPException, r2.R2RequestError) as error:
            print(f"::warning::the {target} agent for {tag} was not published: {error}", file=sys.stderr)
    return published


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["pack", "stage"])
    parser.add_argument("--payload", type=Path, required=True, help="an agent-payload folder, or the .msix holding one")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--archive", default="")
    parser.add_argument("--commit", required=True)
    parser.add_argument("--target", choices=TARGETS, required=True)
    args = parser.parse_args(argv)
    run = pack if args.command == "pack" else stage
    result = run(args.payload, args.out, tag=args.tag, archive=args.archive or args.tag, commit=args.commit,
                 target=args.target)
    if result:
        print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
