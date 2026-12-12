"""Settled archives exercise no-op ownership; positive pool saves use hand-built inputs."""

import harness
import pytest
from test_pool_open import PASS, TARGET, execute

from hermes_upgrade import RELEASES

ENGINE = [harness.Owned(".upgrade"), harness.Owned(".upgrade/**")]
AUTH = [harness.Owned("auth.json")]


EARLY = RELEASES[1 : RELEASES.index("0.21.0") + 1]


@pytest.mark.parametrize(
    "pair",
    [pair for target in EARLY for pair in harness.pairs(target)],
    ids=lambda p: f"{p.lineage}-{p.to_release}",
)
def test_reference_pair(pair, tmp_path):
    root = harness.stage(pair.lineage, pair.from_release, tmp_path)
    files = list(root.rglob("auth.json"))
    before = [(file.stat().st_ino, file.stat().st_mtime_ns) for file in files]
    result, skipped = execute(root, pair.from_release, pair.to_release)
    assert not result.owed
    assert skipped == [True]
    # No save trigger in these inputs: this entire document remains a source-side neighbour.
    assert [(file.stat().st_ino, file.stat().st_mtime_ns) for file in files] == before
    try:
        harness.assert_owned_matches(root, pair.lineage, pair.to_release, owned=AUTH)
        harness.assert_rest_untouched(root, pair.lineage, pair.from_release, owned=ENGINE)
    except AssertionError:
        pytest.fail("Credential archive diverged from its expected target or source partition", pytrace=False)


@pytest.mark.parametrize("release", RELEASES[1:])
@pytest.mark.parametrize("lineage", ["0.20.0", "fresh-0.20.0", "0.20.1"])
def test_target_and_later_stages_are_skipped(lineage, release, tmp_path):
    root = harness.stage(lineage, release, tmp_path)
    files = list(root.rglob("auth.json"))
    before = [(file.read_bytes(), file.stat().st_ino, file.stat().st_mtime_ns) for file in files]
    result, skipped = execute(root)
    assert not result.owed
    assert skipped == [True]
    assert all(
        file.read_bytes() == data and file.stat().st_ino == inode and file.stat().st_mtime_ns == mtime
        for file, (data, inode, mtime) in zip(files, before, strict=True)
    )


def test_first_target_has_a_rich_open_but_no_fresh_driver_open():
    assert {pair.kind for pair in harness.pass_pairs(PASS, TARGET)} == {"rich"}
