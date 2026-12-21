"""Offline validation of the build artifacts: synthetic OCI image layouts built in each test.

Every artifact is untrusted bytes. A valid slim or desktop archive passes and yields its manifest
digest; each way an archive could differ from the image this run built is refused on its own.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import tarfile
from pathlib import Path

import pytest

from scripts.ci.docker_preview import oci

HEAD = "1a2b3c4" + "d" * 33
OCI_INDEX = "application/vnd.oci.image.index.v1+json"
OCI_MANIFEST = "application/vnd.oci.image.manifest.v1+json"
OCI_CONFIG = "application/vnd.oci.image.config.v1+json"
GZIP_LAYER = "application/vnd.oci.image.layer.v1.tar+gzip"


def expected(variant="slim"):
    return oci.Expected(pr=1234, head_sha=HEAD, base="0.23.3", version="0.23.3+12.g1a2b3c4", variant=variant)


def labels(variant="slim"):
    return {
        "org.opencontainers.image.revision": HEAD,
        "org.opencontainers.image.source": "https://github.com/NousResearch/hermes-agent",
        "org.opencontainers.image.version": "0.23.3+12.g1a2b3c4",
        "com.nousresearch.hermes-agent.preview.pr": "1234",
        "com.nousresearch.hermes-agent.preview.variant": variant,
        "com.nousresearch.hermes-agent.preview.base": "0.23.3",
        "org.opencontainers.image.title": "from the base image",
    }


def digest(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def descriptor(media_type: str, data: bytes) -> dict:
    return {"mediaType": media_type, "digest": digest(data), "size": len(data)}


def entry(name, data=b"", kind=tarfile.REGTYPE, linkname=""):
    info = tarfile.TarInfo(name)
    info.type = kind
    info.linkname = linkname
    info.size = len(data) if kind == tarfile.REGTYPE else 0
    info.mode = 0o755 if kind == tarfile.DIRTYPE else 0o644
    return info, data


def blob(data: bytes):
    return entry(f"blobs/sha256/{hashlib.sha256(data).hexdigest()}", data)


def build(path: Path, variant="slim", *, config=None, manifest=None, index=None, members=None,
          layout=b'{"imageLayoutVersion":"1.0.0"}') -> dict:
    """Write an OCI image-layout tar; each hook edits one part before it is serialized."""
    cfg = {"architecture": "amd64", "os": "linux", "config": {"Labels": labels(variant)},
           "rootfs": {"type": "layers", "diff_ids": ["sha256:" + "0" * 64]}}
    if config:
        config(cfg)
    cfg_bytes = json.dumps(cfg).encode()
    layer = b"layer bytes " + variant.encode()
    man = {"schemaVersion": 2, "mediaType": OCI_MANIFEST, "config": descriptor(OCI_CONFIG, cfg_bytes),
           "layers": [descriptor(GZIP_LAYER, layer)]}
    if manifest:
        manifest(man, {"config": cfg_bytes, "layer": layer})
    man_bytes = json.dumps(man).encode()
    idx = {"schemaVersion": 2, "mediaType": OCI_INDEX, "manifests": [descriptor(OCI_MANIFEST, man_bytes)]}
    if index:
        index(idx, {"manifest": man_bytes})
    entries = [entry("blobs", kind=tarfile.DIRTYPE), entry("blobs/sha256", kind=tarfile.DIRTYPE),
               entry("oci-layout", layout), entry("index.json", json.dumps(idx).encode()),
               entry("manifest.json", b'[{"Config": "x"}]'), blob(cfg_bytes), blob(layer), blob(man_bytes)]
    if members:
        members(entries, {"config": cfg_bytes, "layer": layer, "manifest": man_bytes})
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w", format=tarfile.PAX_FORMAT) as archive:
        for info, data in entries:
            archive.addfile(info, io.BytesIO(data) if info.type == tarfile.REGTYPE else None)
    return {"digest": digest(man_bytes), "size": path.stat().st_size}


@pytest.mark.parametrize("variant", ["slim", "desktop"])
def test_a_valid_archive_passes_with_its_manifest_digest(tmp_path, variant):
    path = tmp_path / f"{variant}.oci.tar"
    built = build(path, variant)

    assert oci.validate_archive(path, expected(variant)) == oci.Validated(path, built["digest"], built["size"])


def test_the_ignored_manifest_json_may_be_anything(tmp_path):
    path = tmp_path / "slim.oci.tar"

    def members(entries, parts):
        entries[4] = entry("manifest.json", b"{not json")

    built = build(path, members=members)

    assert oci.validate_archive(path, expected()).manifest_digest == built["digest"]


def add(*extra):
    def members(entries, parts):
        entries.extend(extra)
    return members


def replace_member(name, new):
    def members(entries, parts):
        entries[:] = [new if info.name == name else (info, data) for info, data in entries]
    return members


def drop_blob(part):
    def members(entries, parts):
        name = f"blobs/sha256/{hashlib.sha256(parts[part]).hexdigest()}"
        entries[:] = [(info, data) for info, data in entries if info.name != name]
    return members


def set_config(*keys, value=None, delete=False):
    def hook(cfg):
        target = cfg
        for key in keys[:-1]:
            target = target[key]
        if delete:
            del target[keys[-1]]
        else:
            target[keys[-1]] = value
    return hook


def set_label(key, value=None, delete=False):
    return set_config("config", "Labels", key, value=value, delete=delete)


def up_to(total):
    """Add valid, unreferenced filler blobs until the archive has ``total`` members."""
    def members(entries, parts):
        entries.extend(blob(f"filler {n}".encode()) for n in range(total - len(entries)))
    return members


ARCHIVE_REFUSALS = {
    "symlink": {"members": add(entry("blobs/sha256/" + "f" * 64, kind=tarfile.SYMTYPE, linkname="/etc/passwd"))},
    "hardlink": {"members": add(entry("blobs/sha256/" + "f" * 64, kind=tarfile.LNKTYPE, linkname="index.json"))},
    "char-device": {"members": add(entry("blobs/sha256/" + "f" * 64, kind=tarfile.CHRTYPE))},
    "block-device": {"members": add(entry("blobs/sha256/" + "f" * 64, kind=tarfile.BLKTYPE))},
    "fifo": {"members": add(entry("blobs/sha256/" + "f" * 64, kind=tarfile.FIFOTYPE))},
    "absolute": {"members": add(entry("/oci-layout", b"{}"))},
    "dotdot": {"members": add(entry("blobs/../oci-layout", b"{}"))},
    "dot-slash": {"members": add(entry("./extra", b"{}"))},
    "duplicate": {"members": add(entry("index.json", b"{}"))},
    "duplicate-blob": {"members": lambda entries, parts: entries.append(blob(parts["layer"]))},
    "unknown-file": {"members": add(entry("extra.txt", b"x"))},
    "unknown-blob-name": {"members": add(entry("blobs/sha256/" + "F" * 64, b"x"))},
    "other-directory": {"members": add(entry("blobs/sha512", kind=tarfile.DIRTYPE))},
    "blobs-is-a-file": {"members": replace_member("blobs", entry("blobs", b"x"))},
    "too-many-members": {"members": up_to(oci.MAX_MEMBERS + 1)},
    "layout-version": {"layout": b'{"imageLayoutVersion":"1.1.0"}'},
    "layout-extra-key": {"layout": b'{"imageLayoutVersion":"1.0.0","x":1}'},
    "layout-missing": {"members": lambda entries, parts: entries.pop(2)},
    "index-missing": {"members": lambda entries, parts: entries.pop(3)},
    "index-not-json": {"members": replace_member("index.json", entry("index.json", b"{"))},
    "blob-hash": {"members": add(entry("blobs/sha256/" + "e" * 64, b"not that"))},
    "layer-size": {"manifest": lambda man, parts: man["layers"][0].update(size=len(parts["layer"]) + 1)},
    # JSON `true` equals 1 in Python: a 1-byte layer whose descriptor says `"size": true`.
    "layer-size-bool": {"manifest": lambda man, parts: man["layers"].__setitem__(
                            0, {**descriptor(GZIP_LAYER, b"x"), "size": True}),
                        "members": add(blob(b"x"))},
    "config-size": {"manifest": lambda man, parts: man["config"].update(size=len(parts["config"]) - 1)},
    "manifest-size": {"index": lambda idx, parts: idx["manifests"][0].update(size=len(parts["manifest"]) + 1)},
    "missing-layer-blob": {"members": drop_blob("layer")},
    "missing-config-blob": {"members": drop_blob("config")},
    "missing-manifest-blob": {"members": drop_blob("manifest")},
    "index-schema": {"index": lambda idx, parts: idx.update(schemaVersion=1)},
    "index-two-manifests": {"index": lambda idx, parts: idx["manifests"].append(dict(idx["manifests"][0]))},
    "index-no-manifest": {"index": lambda idx, parts: idx.update(manifests=[])},
    "index-of-index": {"index": lambda idx, parts: idx["manifests"][0].update(mediaType=OCI_INDEX)},
    "docker-manifest-list": {"index": lambda idx, parts: idx["manifests"][0].update(
        mediaType="application/vnd.docker.distribution.manifest.list.v2+json")},
    "docker-manifest": {"index": lambda idx, parts: idx["manifests"][0].update(
        mediaType="application/vnd.docker.distribution.manifest.v2+json")},
    "index-media-type": {"index": lambda idx, parts: idx.update(
        mediaType="application/vnd.docker.distribution.manifest.list.v2+json")},
    "manifest-schema": {"manifest": lambda man, parts: man.update(schemaVersion=1)},
    "manifest-media-type": {"manifest": lambda man, parts: man.update(mediaType=OCI_INDEX)},
    "config-media-type": {"manifest": lambda man, parts: man["config"].update(
        mediaType="application/vnd.docker.container.image.v1+json")},
    "layer-media-type": {"manifest": lambda man, parts: man["layers"][0].update(
        mediaType="application/vnd.docker.image.rootfs.foreign.diff.tar.gzip")},
    "foreign-urls": {"manifest": lambda man, parts: man["layers"][0].update(urls=["https://example.test/layer"])},
    "os": {"config": set_config("os", value="windows")},
    "architecture": {"config": set_config("architecture", value="arm64")},
    "arch-variant": {"config": set_config("variant", value="v8")},
    "label-revision": {"config": set_label("org.opencontainers.image.revision", "f" * 40)},
    "label-source": {"config": set_label("org.opencontainers.image.source", "https://github.com/someone/hermes-agent")},
    "label-version": {"config": set_label("org.opencontainers.image.version", "0.23.3")},
    "label-pr": {"config": set_label("com.nousresearch.hermes-agent.preview.pr", "1235")},
    "label-variant": {"config": set_label("com.nousresearch.hermes-agent.preview.variant", "desktop")},
    "label-base": {"config": set_label("com.nousresearch.hermes-agent.preview.base", "0.23.2")},
    "label-missing": {"config": set_label("com.nousresearch.hermes-agent.preview.pr", delete=True)},
    "labels-null": {"config": set_config("config", "Labels", value=None)},
    "config-too-big": {"config": set_config("padding", value="x" * (1024 * 1024))},
}


@pytest.mark.parametrize("case", sorted(ARCHIVE_REFUSALS))
def test_every_archive_difference_is_refused(tmp_path, case):
    path = tmp_path / "slim.oci.tar"
    build(path, **ARCHIVE_REFUSALS[case])

    with pytest.raises(oci.ArchiveRefused):
        oci.validate_archive(path, expected())


def test_an_archive_of_exactly_512_members_passes(tmp_path):
    path = tmp_path / "slim.oci.tar"
    built = build(path, members=up_to(512))

    with tarfile.open(path) as archive:
        assert len(archive.getmembers()) == 512
    assert oci.validate_archive(path, expected()).manifest_digest == built["digest"]


def test_an_archive_of_513_members_is_refused(tmp_path):
    path = tmp_path / "slim.oci.tar"
    build(path, members=up_to(513))

    with tarfile.open(path) as archive:
        assert len(archive.getmembers()) == 513
    with pytest.raises(oci.ArchiveRefused, match="more than 512 members"):
        oci.validate_archive(path, expected())


def test_a_gzipped_archive_is_refused(tmp_path):
    plain = tmp_path / "plain.tar"
    build(plain)
    path = tmp_path / "slim.oci.tar"
    with tarfile.open(path, "w:gz") as archive, tarfile.open(plain) as source:
        for info in source.getmembers():
            archive.addfile(info, source.extractfile(info) if info.isreg() else None)

    with pytest.raises(oci.ArchiveRefused):
        oci.validate_archive(path, expected())


def artifacts(tmp_path, variants=("slim", "desktop")):
    root = tmp_path / "in"
    built = {}
    for variant in variants:
        built[variant] = build(root / f"preview-image-{variant}" / f"{variant}.oci.tar", variant)
    return root, built


EXPECTED = {variant: expected(variant) for variant in ("slim", "desktop")}


def test_the_artifact_set_is_exactly_the_planned_variants(tmp_path):
    root, built = artifacts(tmp_path)

    result = oci.validate_artifacts(root, ["slim", "desktop"], EXPECTED)

    assert {variant: value.manifest_digest for variant, value in result.items()} == {
        variant: built[variant]["digest"] for variant in ("slim", "desktop")}


def test_nothing_planned_and_nothing_downloaded_is_fine(tmp_path):
    assert oci.validate_artifacts(tmp_path / "in", [], EXPECTED) == {}


def symlinked_artifact(root):
    path = root / "preview-image-desktop" / "desktop.oci.tar"
    real = root.parent / "elsewhere.tar"
    path.rename(real)
    os.symlink(real, path)


SET_REFUSALS = {
    "extra-artifact": lambda root: build(root / "preview-image-arm64" / "arm64.oci.tar"),
    "extra-file-in-root": lambda root: (root / "notes.txt").write_text("x"),
    "missing-artifact": lambda root: [p.unlink() for p in (root / "preview-image-desktop").iterdir()]
    and (root / "preview-image-desktop").rmdir(),
    "symlinked-archive": symlinked_artifact,
    "two-files": lambda root: (root / "preview-image-desktop" / "other.tar").write_bytes(b"x"),
    "wrong-file-name": lambda root: (root / "preview-image-desktop" / "desktop.oci.tar").rename(
        root / "preview-image-desktop" / "slim.oci.tar"),
    "archive-is-directory": lambda root: ((root / "preview-image-desktop" / "desktop.oci.tar").unlink(),
                                          (root / "preview-image-desktop" / "desktop.oci.tar").mkdir()),
    "swapped": lambda root: (root / "preview-image-desktop" / "desktop.oci.tar").write_bytes(
        (root / "preview-image-slim" / "slim.oci.tar").read_bytes()),
}


@pytest.mark.parametrize("case", sorted(SET_REFUSALS))
def test_any_other_artifact_set_refuses_all(tmp_path, case):
    root, _ = artifacts(tmp_path)
    SET_REFUSALS[case](root)

    with pytest.raises(oci.ArchiveRefused):
        oci.validate_artifacts(root, ["slim", "desktop"], EXPECTED)


def test_an_artifact_for_an_unplanned_variant_refuses(tmp_path):
    root, _ = artifacts(tmp_path)

    with pytest.raises(oci.ArchiveRefused):
        oci.validate_artifacts(root, ["slim"], EXPECTED)


def test_an_archive_over_12_gib_is_refused_before_reading(tmp_path):
    """A valid archive padded (sparsely) past 12 GiB: only the size check can refuse it."""
    root = tmp_path / "in"
    path = root / "preview-image-slim" / "slim.oci.tar"
    build(path)
    with open(path, "r+b") as handle:
        handle.truncate(12 * 1024**3 + 1)

    with pytest.raises(oci.ArchiveRefused):
        oci.validate_artifacts(root, ["slim"], EXPECTED)


def env_for(tmp_path, **overrides):
    env = {"PR": "1234", "HEAD_SHA": HEAD, "BASE": "0.23.3", "VERSION": "0.23.3+12.g1a2b3c4",
           "VARIANTS": '["slim","desktop"]', "RUNNER_TEMP": str(tmp_path), "GITHUB_RUN_ATTEMPT": "1"}
    env.update(overrides)
    return env


def test_main_writes_validated_json(tmp_path):
    _, built = artifacts(tmp_path)

    assert oci.main(env_for(tmp_path)) == 0
    assert (tmp_path / "validated.json").is_file()
    data = json.loads((tmp_path / "validated.json").read_text(encoding="utf-8"))
    assert data == {variant: {"path": str(tmp_path / "in" / f"preview-image-{variant}" / f"{variant}.oci.tar"),
                              "manifestDigest": built[variant]["digest"], "size": built[variant]["size"]}
                    for variant in ("slim", "desktop")}


@pytest.mark.parametrize("override", [{"GITHUB_RUN_ATTEMPT": "2"}, {"VARIANTS": '["slim","slim"]'},
                                      {"VARIANTS": '["arm64"]'}, {"VARIANTS": "slim"}, {"VARIANTS": '["desktop","slim"]'},
                                      {"PR": "1235"}, {"PR": "x"}, {"HEAD_SHA": "f" * 40}, {"BASE": "0.23"},
                                      {"VERSION": "0.23.3"}, {"RUNNER_TEMP": ""}],
                         ids=lambda o: ",".join(f"{k}={v}" for k, v in o.items()))
def test_main_refuses_without_writing_validated_json(tmp_path, override, capsys):
    artifacts(tmp_path)

    assert oci.main(env_for(tmp_path, **override)) == 1
    assert not (tmp_path / "validated.json").exists()
    assert [line for line in capsys.readouterr().out.splitlines() if line.startswith("::error ")]


def test_main_with_nothing_to_validate_writes_an_empty_object(tmp_path):
    assert oci.main(env_for(tmp_path, VARIANTS="[]")) == 0
    assert (tmp_path / "validated.json").is_file()
    assert json.loads((tmp_path / "validated.json").read_text(encoding="utf-8")) == {}
