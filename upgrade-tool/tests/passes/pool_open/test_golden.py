"""Settled archives exercise no-op ownership; positive pool saves use hand-built inputs."""

import harness
import pytest
from test_pool_open import PASS, TARGET, execute

from hermes_upgrade import RELEASES
from hermes_upgrade.engine.versions import index_of

ENGINE = [harness.Owned(".upgrade"), harness.Owned(".upgrade/**")]
SINGLETON = [harness.Owned(".anthropic_oauth.json")]
AUTH = [harness.Owned("auth.json")]


EARLY = RELEASES[1 : RELEASES.index("0.21.5") + 1]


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
    assert [(file.stat().st_ino, file.stat().st_mtime_ns) for file in files] == before
    owned = [] if pair.kind == "fresh" else list(AUTH)
    if pair.kind == "rich" and index_of(pair.to_release) >= index_of("0.21.1"):
        owned += SINGLETON
    try:
        harness.assert_owned_matches(root, pair.lineage, pair.to_release, owned=owned)
        harness.assert_rest_untouched(root, pair.lineage, pair.from_release, owned=[*ENGINE, *owned])
    except AssertionError:
        pytest.fail("Credential archive diverged from its expected target or source partition", pytrace=False)


@pytest.mark.parametrize(
    "target,release",
    [
        (target, release)
        for target in (TARGET, "0.21.4", "0.21.5")
        for release in RELEASES[index_of(target) :]
    ],
)
@pytest.mark.parametrize("lineage", ["0.20.0", "fresh-0.20.0", "0.20.1"])
def test_target_and_later_stages_are_skipped(lineage, target, release, tmp_path):
    root = harness.stage(lineage, release, tmp_path)
    files = list(root.rglob("auth.json"))
    before = [(file.read_bytes(), file.stat().st_ino, file.stat().st_mtime_ns) for file in files]
    result, skipped = execute(root, RELEASES[index_of(target) - 1], target)
    assert not result.owed
    assert skipped == [True]
    assert all(
        file.read_bytes() == data and file.stat().st_ino == inode and file.stat().st_mtime_ns == mtime
        for file, (data, inode, mtime) in zip(files, before, strict=True)
    )


def test_first_target_has_a_rich_open_but_no_fresh_driver_open():
    assert {pair.kind for pair in harness.pass_pairs(PASS, TARGET)} == {"rich"}
