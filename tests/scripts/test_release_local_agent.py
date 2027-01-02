"""The standalone agent Hermes Light downloads is offered only once its canary's Linux builds are admitted."""
from __future__ import annotations

import hashlib
import io
import json
import os
import tarfile

import pytest

from scripts.releases import linux, local_agent
from tests.scripts import test_release_r2
from tests.scripts.test_release_linux import COMMIT, _stage_both_arches_via_handoff

TAG = "canary.20270102T010203Z-v1.1.2"
pytest.importorskip("compression.zstd")
pytestmark = pytest.mark.platforms("linux")
r2_server = test_release_r2.r2_server


def _payload(root, arch, tag=TAG):
    payload = root / arch / "agent-payload"
    (payload / "hermes-agent").mkdir(parents=True)
    (payload / "bin").mkdir()
    (payload / "manifest.json").write_text(json.dumps({"target": f"linux-{arch}", "repo": "hermes-agent"}))
    (payload / "hermes-agent" / "install-stamp.json").write_text(json.dumps({"tag": tag, "commit": COMMIT}))
    (payload / "bin" / "hermes").write_text("#!/bin/sh\n")
    (payload / "bin" / "hermes").chmod(0o755)
    (payload / "bin" / "hermes-canary").symlink_to("hermes")
    return payload


def _publish(monkeypatch, smoke="true"):
    for key, value in {"RELEASE_TAG": TAG, "RELEASE_ARCHIVE_TAG": TAG, "RELEASE_COMMIT": COMMIT,
                       "LINUX_X64_STAGED": "true", "LINUX_X64_SMOKE_PASSED": smoke, "LINUX_ARM64_STAGED": "true",
                       "LINUX_ARM64_SMOKE_PASSED": "true", "PUBLISH_CANARY_RESULT": "success"}.items():
        monkeypatch.setenv(key, value)
    assert linux.main(["publish"]) == 0


def test_the_agent_is_offered_only_after_admission_and_matches_its_archive(tmp_path, request, monkeypatch):
    r2_server = request.getfixturevalue("r2_server")
    _stage_both_arches_via_handoff(tmp_path, TAG)
    local_agent.stage(_payload(tmp_path, "x64"), tmp_path / "out", tag=TAG, archive=TAG, commit=COMMIT, arch="x64")
    prefix = f"releases/tag/{TAG}/"
    key = prefix + local_agent.manifest_name("x64")

    _publish(monkeypatch, smoke="false")
    assert key not in r2_server.store

    _publish(monkeypatch)
    _publish(monkeypatch)
    manifest = json.loads(r2_server.store[key][0])
    archive = r2_server.store[prefix + manifest["file"]][0]
    assert (manifest["tag"], manifest["commit"], manifest["size"], manifest["sha256"]) == (
        TAG, COMMIT, len(archive), hashlib.sha256(archive).hexdigest())
    # The arch that staged nothing is skipped without holding back the feeds.
    assert prefix + local_agent.manifest_name("arm64") not in r2_server.store
    assert "releases/linux/canary/canary-linux-arm64.yml" in r2_server.store

    unpacked = tmp_path / "unpacked"
    unpacked.mkdir()
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:zst") as tar:
        tar.extractall(unpacked, filter="tar")
    assert (unpacked / "agent-payload" / "bin" / "hermes-canary").readlink().name == "hermes"
    assert (unpacked / "agent-payload" / "bin" / "hermes").stat().st_mode & 0o111


def test_another_releases_payload_is_never_packed(tmp_path):
    payload = _payload(tmp_path, "x64", tag="canary.20270101T010203Z-v1.1.2")
    with pytest.raises(ValueError):
        local_agent.pack(payload, tmp_path / "out", tag=TAG, commit=COMMIT, arch="x64")
    with pytest.raises(ValueError):
        local_agent.pack(_payload(tmp_path, "arm64"), tmp_path / "out", tag=TAG, commit=COMMIT, arch="x64")


def _unpacked_size(tmp_path, payload):
    manifest = local_agent.pack(payload, tmp_path / "out", tag=TAG, commit=COMMIT, arch="x64")
    return json.loads(manifest.read_text())["unpackedSize"]


def test_the_published_disk_size_counts_whole_blocks_once(tmp_path):
    payload = _payload(tmp_path, "x64")
    before = _unpacked_size(tmp_path, payload)
    (payload / "lib").mkdir()
    (payload / "lib" / "small").write_bytes(b"x" * 10)
    (payload / "lib" / "large").write_bytes(b"x" * 5000)
    (payload / "lib" / "empty").touch()
    (payload / "lib" / "short").symlink_to("small")
    (payload / "lib" / "long").symlink_to("./" * 40 + "small")
    os.link(payload / "lib" / "large", payload / "lib" / "again")

    assert _unpacked_size(tmp_path, payload) - before == (1 + 1 + 2 + 1) * 4096
