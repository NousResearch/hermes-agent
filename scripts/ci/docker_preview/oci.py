"""The ``publish/validate`` step: offline checks of the untrusted build artifacts.

Everything ``build`` uploads is attacker-controlled bytes. Before any credential is in reach,
the artifact set must be exactly ``preview-image-<variant>`` for the planned variants, each one
regular file ``<variant>.oci.tar``, and each archive an OCI image layout holding exactly one
``linux/amd64`` image manifest whose config carries this run's six labels. The tar is read in
place (nothing is extracted, loaded or run); every blob is hashed against its name and every
descriptor's size and blob are checked. The result names only the validated local paths and
manifest digests; the publish step re-renders tags from the trusted plan outputs.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import tarfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from scripts.ci.docker_preview import actions, pr, stamp, tags

SOURCE_URL = "https://github.com/NousResearch/hermes-agent"
VARIANTS = ("slim", "desktop")
LABEL_REVISION = "org.opencontainers.image.revision"
LABEL_SOURCE = "org.opencontainers.image.source"
LABEL_VERSION = "org.opencontainers.image.version"
LABEL_PR = "com.nousresearch.hermes-agent.preview.pr"
LABEL_VARIANT = "com.nousresearch.hermes-agent.preview.variant"
LABEL_BASE = "com.nousresearch.hermes-agent.preview.base"

OCI_INDEX = "application/vnd.oci.image.index.v1+json"
OCI_MANIFEST = "application/vnd.oci.image.manifest.v1+json"
OCI_CONFIG = "application/vnd.oci.image.config.v1+json"
LAYER_TYPES = frozenset({
    "application/vnd.oci.image.layer.v1.tar",
    "application/vnd.oci.image.layer.v1.tar+gzip",
    "application/vnd.oci.image.layer.v1.tar+zstd",
})
MAX_ARCHIVE_BYTES = 12 * 1024**3
MAX_MEMBERS = 512
MAX_JSON_BYTES = 1024 * 1024
_FILES = frozenset({"oci-layout", "index.json", "manifest.json"})
_DIRECTORIES = frozenset({"blobs", "blobs/sha256"})
_BLOB = re.compile(r"blobs/sha256/([0-9a-f]{64})")
_CHUNK = 1024 * 1024


class ArchiveRefused(Exception):
    """An artifact is not exactly the image this run built."""


@dataclass(frozen=True)
class Expected:
    pr: int
    head_sha: str
    base: str
    version: str
    variant: str


@dataclass(frozen=True)
class Validated:
    path: Path
    manifest_digest: str
    size: int


def expected_labels(expected: Expected) -> dict[str, str]:
    """The six labels the trusted build sets on the image of ``expected``."""
    return {
        LABEL_REVISION: expected.head_sha,
        LABEL_SOURCE: SOURCE_URL,
        LABEL_VERSION: expected.version,
        LABEL_PR: str(expected.pr),
        LABEL_VARIANT: expected.variant,
        LABEL_BASE: expected.base,
    }


def _members(archive: tarfile.TarFile) -> dict[str, tarfile.TarInfo]:
    members: dict[str, tarfile.TarInfo] = {}
    while (member := archive.next()) is not None:
        if len(members) == MAX_MEMBERS:
            raise ArchiveRefused(f"more than {MAX_MEMBERS} members")
        name = member.name
        if name in members:
            raise ArchiveRefused(f"duplicate member {name!r}")
        if name in _DIRECTORIES:
            if not member.isdir():
                raise ArchiveRefused(f"{name!r} is not a directory")
        elif name in _FILES or _BLOB.fullmatch(name):
            if not member.isreg():
                raise ArchiveRefused(f"{name!r} is not a regular file")
        else:
            raise ArchiveRefused(f"unexpected member {name!r}")
        members[name] = member
    return members


def _read(archive: tarfile.TarFile, member: tarfile.TarInfo, limit: int = MAX_JSON_BYTES) -> bytes:
    if member.size > limit:
        raise ArchiveRefused(f"{member.name!r} is larger than {limit} bytes")
    handle = archive.extractfile(member)
    return handle.read() if handle is not None else b""


def _json(data: bytes, what: str) -> dict:
    try:
        value = json.loads(data)
    except ValueError:
        raise ArchiveRefused(f"{what} is not JSON") from None
    if not isinstance(value, dict):
        raise ArchiveRefused(f"{what} is not a JSON object")
    return value


def _blob_sizes(archive: tarfile.TarFile, members: dict[str, tarfile.TarInfo]) -> dict[str, int]:
    """``sha256:<hex> -> size`` of every blob, each hashed against its name."""
    sizes = {}
    for name, member in members.items():
        match = _BLOB.fullmatch(name)
        if match is None:
            continue
        digest = hashlib.sha256()
        handle = archive.extractfile(member)
        while handle is not None and (chunk := handle.read(_CHUNK)):
            digest.update(chunk)
        if digest.hexdigest() != match.group(1):
            raise ArchiveRefused(f"blob {name!r} does not match its digest")
        sizes[f"sha256:{match.group(1)}"] = member.size
    return sizes


def _descriptor(value: object, media_types: frozenset[str], sizes: dict[str, int], what: str) -> str:
    if not isinstance(value, dict) or value.get("mediaType") not in media_types:
        raise ArchiveRefused(f"{what} has an unexpected media type")
    if "urls" in value:
        raise ArchiveRefused(f"{what} names foreign URLs")
    digest, size = value.get("digest"), value.get("size")
    if digest not in sizes:
        raise ArchiveRefused(f"{what}'s blob is missing")
    if isinstance(size, bool) or size != sizes[digest]:
        raise ArchiveRefused(f"{what}'s size does not match its blob")
    return digest


def _blob(archive: tarfile.TarFile, members: dict[str, tarfile.TarInfo], digest: str, what: str) -> dict:
    return _json(_read(archive, members[f"blobs/sha256/{digest.removeprefix('sha256:')}"]), what)


def validate_archive(path: Path, expected: Expected) -> Validated:
    """The manifest digest of the archive at ``path``, or ``ArchiveRefused``."""
    entry = os.lstat(path)
    if not stat.S_ISREG(entry.st_mode) or entry.st_size > MAX_ARCHIVE_BYTES:
        raise ArchiveRefused(f"{path.name} is not a regular file of at most 12 GiB")
    try:
        with tarfile.open(path, mode="r:") as archive:
            members = _members(archive)
            for name in ("oci-layout", "index.json"):
                if name not in members:
                    raise ArchiveRefused(f"{name} is missing")
            if _json(_read(archive, members["oci-layout"]), "oci-layout") != {"imageLayoutVersion": "1.0.0"}:
                raise ArchiveRefused("oci-layout is not version 1.0.0")
            sizes = _blob_sizes(archive, members)
            index = _json(_read(archive, members["index.json"]), "index.json")
            if index.get("schemaVersion") != 2 or index.get("mediaType", OCI_INDEX) != OCI_INDEX:
                raise ArchiveRefused("index.json is not an OCI image index")
            manifests = index.get("manifests")
            if not isinstance(manifests, list) or len(manifests) != 1:
                raise ArchiveRefused("index.json must name exactly one manifest")
            manifest_digest = _descriptor(manifests[0], frozenset({OCI_MANIFEST}), sizes, "the manifest")
            manifest = _blob(archive, members, manifest_digest, "the manifest")
            if manifest.get("schemaVersion") != 2 or manifest.get("mediaType", OCI_MANIFEST) != OCI_MANIFEST:
                raise ArchiveRefused("the manifest is not an OCI image manifest")
            config_digest = _descriptor(manifest.get("config"), frozenset({OCI_CONFIG}), sizes, "the config")
            layers = manifest.get("layers")
            if not isinstance(layers, list) or not layers:
                raise ArchiveRefused("the manifest has no layers")
            for layer in layers:
                _descriptor(layer, LAYER_TYPES, sizes, "a layer")
            config = _blob(archive, members, config_digest, "the config")
    except tarfile.TarError as error:
        raise ArchiveRefused(f"{path.name} is not a plain tar archive ({type(error).__name__})") from None
    if config.get("os") != "linux" or config.get("architecture") != "amd64" or "variant" in config:
        raise ArchiveRefused("the image is not linux/amd64")
    image_labels = config.get("config", {}).get("Labels") if isinstance(config.get("config"), dict) else None
    image_labels = image_labels if isinstance(image_labels, dict) else {}
    for key, value in expected_labels(expected).items():
        if image_labels.get(key) != value:
            raise ArchiveRefused(f"label {key} is not this run's value")
    return Validated(path, manifest_digest, entry.st_size)


def _entries(directory: Path) -> set[str]:
    try:
        entry = os.lstat(directory)
    except FileNotFoundError:
        return set()
    if not stat.S_ISDIR(entry.st_mode):
        raise ArchiveRefused(f"{directory.name} is not a directory")
    return set(os.listdir(directory))


def validate_artifacts(root: Path, variants: list[str], expected: Mapping[str, Expected]) -> dict[str, Validated]:
    """Every planned variant's validated archive under ``root``; any other set refuses all."""
    if _entries(root) != {f"preview-image-{variant}" for variant in variants}:
        raise ArchiveRefused("the artifacts are not exactly the planned variants")
    result = {}
    for variant in variants:
        directory = root / f"preview-image-{variant}"
        if _entries(directory) != {f"{variant}.oci.tar"}:
            raise ArchiveRefused(f"preview-image-{variant} must hold exactly {variant}.oci.tar")
        result[variant] = validate_archive(directory / f"{variant}.oci.tar", expected[variant])
    return result


def parse_variants(value: str) -> list[str] | None:
    """The planned variants (a JSON list in the order slim, desktop), or None."""
    try:
        variants = json.loads(value)
    except ValueError:
        return None
    if not isinstance(variants, list) or variants != [variant for variant in VARIANTS if variant in variants]:
        return None
    return variants


def _expected(env: Mapping[str, str]) -> dict[str, Expected] | None:
    try:
        tags.render(env.get("BASE", ""), int(env.get("PR", "")), env.get("HEAD_SHA", ""))
    except (tags.PreviewTagError, ValueError):
        return None
    if (pr.PR_PATTERN.fullmatch(env["PR"]) is None or pr.SHA_PATTERN.fullmatch(env["HEAD_SHA"]) is None
            or stamp.VERSION_PATTERN.fullmatch(env.get("VERSION", "")) is None):
        return None
    return {variant: Expected(int(env["PR"]), env["HEAD_SHA"], env["BASE"], env["VERSION"], variant)
            for variant in VARIANTS}


def main(env: Mapping[str, str]) -> int:
    if env.get("GITHUB_RUN_ATTEMPT") != "1":
        actions.annotate("error", "Preview validation refused", "re-runs are refused; comment /preview with the full head SHA again")
        return 1
    variants = parse_variants(env.get("VARIANTS", ""))
    expected = _expected(env)
    temp = env.get("RUNNER_TEMP", "")
    if variants is None or expected is None or not temp:
        actions.annotate("error", "Preview validation refused", "the plan outputs are not valid")
        return 1
    try:
        validated = validate_artifacts(Path(temp) / "in", variants, expected)
    except (ArchiveRefused, OSError) as refused:
        actions.annotate("error", "Preview artifacts refused", str(refused))
        return 1
    data = {variant: {"path": str(value.path), "manifestDigest": value.manifest_digest, "size": value.size}
            for variant, value in validated.items()}
    target = Path(temp) / "validated.json"
    partial = target.with_name("validated.json.partial")
    partial.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(partial, target)
    for variant, value in validated.items():
        print(f"{variant}: {value.manifest_digest} ({value.size} bytes)")
    return 0
