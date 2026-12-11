"""Comparisons exercise unpacked homes, including the named profile."""

import sqlite3
from contextlib import closing
from itertools import pairwise

import pytest
from dump import compare_modes
from harness import assert_matches, compare, expected, lineages, pairs, stage, witnesses

from hermes_upgrade import RELEASES

SEED = "0.20.0"


def test_pairs_follow_data_order():
    assert pairs(RELEASES[0]) == []
    for i, (before, after) in enumerate(pairwise(RELEASES), 1):
        rich = [(seed, before, after) for seed in RELEASES[:i]]
        fresh = [("fresh-" + seed, before, after) for seed in RELEASES[:i]]
        assert pairs(after) == rich + fresh
        assert [p.kind for p in pairs(after)] == ["rich"] * i + ["fresh"] * i
    assert pairs("0.22.1", "rich")[-1] == ("0.22.2", "0.22.2", "0.22.1")
    assert [r.seed for r in lineages("fresh")] == list(RELEASES)
    assert lineages() == lineages("rich") + lineages("fresh")


def test_witness_and_rejected_input(tmp_path):
    assert witnesses("config-backups-permissions") == [("0.23.1", "0.23.1", "0.23.2")]
    assert not witnesses("config-first-stamp")
    assert expected("negative-duplicate", "0.21.5") != expected("0.21.5", "0.21.5")
    with pytest.raises(ValueError, match="no stage"):
        stage("negative-duplicate", "0.21.6", tmp_path)


def test_whole_tree_and_pair(tmp_path):
    seed = "0.23.0"
    home = stage(seed, seed, tmp_path)
    assert_matches(home, seed, seed, data=["**"])
    diff = "\n".join(compare(home, seed, "0.23.1", data=["config.yaml", "state.db"]))
    for part in (
        "_config_version: 52",
        "_config_version: 53",
        "state.db::schema_version",
        '"version": 32',
        '"version": 33',
        "DDL",
        "profiles/fixture/config.yaml",
    ):
        assert part in diff
    assert "backups/" not in diff


def test_asymmetric_missing_paths(tmp_path):
    home = stage(SEED, SEED, tmp_path)
    (home / "profiles/fixture/config.yaml").unlink()
    (home / "added.yaml").touch()
    with pytest.raises(AssertionError) as failure:
        assert_matches(home, SEED, SEED, data=["*.yaml"])
    assert "profiles/fixture/config.yaml" in str(failure.value)
    assert "added.yaml" in str(failure.value)


@pytest.mark.parametrize(
    ("target", "store", "masked", "neighbour", "marker"),
    [
        (
            "0.21.1",
            "profiles/fixture/state.db",
            "UPDATE state_meta SET value='volatile' WHERE key='db_file_generation'",
            "UPDATE state_meta SET value='stable' WHERE key='fts_storage_version'",
            "stable",
        ),
        (
            "0.21.4",
            "shared-state.db",
            "UPDATE hosted_room_legacy_imports SET imported_at=999999",
            "UPDATE hosted_room_legacy_imports SET rooms=777",
            '"rooms": 777',
        ),
        (
            "0.21.6",
            "state.db",
            "UPDATE messages SET message_uid='volatile' WHERE id=6",
            "UPDATE messages SET content='stable' WHERE id=6",
            "stable",
        ),
    ],
)
def test_column_masks(tmp_path, target, store, masked, neighbour, marker):
    home = stage(SEED, target, tmp_path)
    with closing(sqlite3.connect(home / store, autocommit=True)) as db:
        assert db.execute(masked).rowcount == 1
    assert_matches(home, SEED, target, data=["**"])
    with closing(sqlite3.connect(home / store, autocommit=True)) as db:
        assert db.execute(neighbour).rowcount == 1
    diff = "\n".join(compare(home, SEED, target, data=["**"]))
    assert marker in diff and "volatile" not in diff and "999999" not in diff


def test_backup_names_only(tmp_path):
    target = "0.21.4"
    home = stage(SEED, target, tmp_path)
    folder = home / "profiles/fixture/backups/config"
    backup = max(folder.glob("config.yaml.good.*"))
    renamed = backup.rename(folder / "config.yaml.good.20261212-120000")
    data = ["backups/config/*"]
    assert_matches(home, SEED, target, data=data)
    if compare_modes():
        mode = renamed.stat().st_mode
        renamed.chmod(mode ^ 0o100)
        assert compare(home, SEED, target, data=data)
        renamed.chmod(mode)
    renamed.write_bytes(b"corrupt")
    assert compare(home, SEED, target, data=data)


def test_no_mask_on_identical_replay(tmp_path):
    target = "0.21.7"
    home = stage(SEED, target, tmp_path)
    backup = max((home / "backups/config").glob("config.yaml.good.*"))
    backup.rename(backup.with_name("config.yaml.good.20261212-120000"))
    with closing(sqlite3.connect(home / "state.db", autocommit=True)) as db:
        db.execute("UPDATE messages SET message_uid='distinct' WHERE id=6")
    diff = "\n".join(compare(home, SEED, target, data=["**"]))
    assert "distinct" in diff and "20261212-120000" in diff
