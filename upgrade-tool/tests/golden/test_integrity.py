"""Exercise both complete triangles and the distinct rejected input."""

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
    records = manifest["lineages"]
    assert records == [
        {"name": prefix + release, "kind": kind, "seed": release}
        for kind, prefix in (("rich", ""), ("fresh", "fresh-"))
        for release in RELEASES
    ]
    assert list(stages) == [record["name"] for record in records]
    for record in records:
        assert list(stages[record["name"]]) == list(RELEASES[RELEASES.index(record["seed"]) :])
    negative = manifest["negative-duplicate"]
    assert negative["seed"] == "0.21.5" and negative["rejected_by"] == "0.21.6"
    stages["negative-duplicate"] = {negative["seed"]: negative}
    files = set(DATA.rglob("*.tar.xz"))
    for name, lineage in stages.items():
        for release, info in lineage.items():
            path = DATA / name / f"{release}.tar.xz"
            files.remove(path)
            compressed = path.read_bytes()
            assert len(compressed) == info["xz_bytes"], path
            tar = lzma.decompress(compressed)
            assert len(tar) == info["tar_bytes"], path
            assert sha256(tar).hexdigest() == info["tar_sha256"], path
            with TemporaryDirectory(dir=tmp_path) as dest:
                tree = stage_snapshot(unpack(tar, Path(dest)), tar)
                dump = canonical(tree)
            assert len(dump) == info["snapshot_bytes"], path
            assert sha256(dump).hexdigest() == info["snapshot_sha256"], path
            if name == f"fresh-{release}":
                assert {k for k, v in tree.items() if not v.get("dir")} <= STARTUP_FILES, path
    assert not files


# Union of the files created by the 33 empty-root startups. No profile, authored
# config, credentials, user skill, cron jobs, pairing, etc. may leak into them.
STARTUP_FILES = set(
    [
        ".install_id.lock",
        ".skills_prompt_snapshot.json",
        "SOUL.md",
        "cache/schema_columns.json",
        "channel_directory.json",
        "cron/.jobs.lock",
        "cron/executions.db",
        "install_id",
        "kanban.db",
        "kanban.db.init.lock",
        "projects.db",
        "state.db",
        "state.db.fts_rebuild.lock",
        "state.db.quarantine.lock",
    ]
)
