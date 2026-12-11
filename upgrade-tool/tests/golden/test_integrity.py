"""Exercise the full matrix, not just the stages used by current pass tests."""

import json
import lzma
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from archives import DATA, unpack
from dump import canonical, stage_snapshot

from hermes_upgrade import RELEASES


def test_integrity(tmp_path):
    manifest = json.loads((DATA / "manifest.json").read_bytes())
    assert tuple(manifest["releases"]) == RELEASES
    stages = manifest["stages"]
    assert list(stages) == list(RELEASES)
    files = set(DATA.rglob("*.tar.xz"))
    for i, seed in enumerate(RELEASES):
        assert list(stages[seed]) == list(RELEASES[i:])
        for release, info in stages[seed].items():
            path = DATA / seed / f"{release}.tar.xz"
            files.remove(path)
            compressed = path.read_bytes()
            assert len(compressed) == info["xz_bytes"], path
            tar = lzma.decompress(compressed)
            assert len(tar) == info["tar_bytes"], path
            assert sha256(tar).hexdigest() == info["tar_sha256"], path
            with TemporaryDirectory(dir=tmp_path) as dest:
                dump = canonical(stage_snapshot(unpack(tar, Path(dest)), tar))
            assert len(dump) == info["snapshot_bytes"], path
            assert sha256(dump).hexdigest() == info["snapshot_sha256"], path
    assert not files
