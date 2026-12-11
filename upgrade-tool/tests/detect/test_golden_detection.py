"""The expected equivalence relation comes from the masked dumps, not the marker registry."""

import json
from itertools import pairwise

import pytest
from harness import BACKUP, COLUMNS, DATA, compare, stage
from test_detection import tree

from hermes_upgrade import RELEASES, migrations
from hermes_upgrade.detect import detect
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.versions import index_of, successor


@pytest.fixture(scope="module")
def groups(tmp_path_factory):
    # Independent seeds differ even when the releases don't. Compare only
    # adjacent stages in one lineage with the incoming pair's actual masks.
    base = RELEASES[0]
    result = {base: (base, [])}
    for before, after in pairwise(RELEASES):
        previous = stage(base, before, tmp_path_factory.mktemp("pair"))
        diff = compare(previous, base, after, data=["**"])
        paths = sorted({line.split(":")[0].split(" ")[0] for line in diff})
        result[after] = (after if diff else result[before][0], paths)
    return result


# Expected milestone sets of the actual driver members, independent of production
# predicates. In particular _connect without initialization doesn't date a DB.
BOARD = "0.20.1 0.21.1 0.21.4 1.0.0"
EXEC = "0.20.6 0.21.1 0.21.2 0.21.4 0.21.6 0.22.6"
STORES = {
    "state.db": (
        "0.20.1 0.20.2 0.20.6 0.21.0 0.21.1 0.21.2 0.21.4 0.21.5 0.21.6 0.22.1 0.22.3 "
        "0.22.6 0.22.7 0.23.1 0.23.2 0.23.6 1.0.0"
    ),
    "shared-state.db": "0.21.0 0.21.4 0.22.1 0.22.6 0.22.7 0.23.1",
    "kanban.db": BOARD,
    "kanban/boards/sample/kanban.db": BOARD,
    "cron/executions.db": EXEC,
    "cron/notepad.db": "0.20.1",
    "cron/deliveries.db": "0.21.1 0.21.4",
    "response_store.db": "0.22.1",
    "runs_idempotency.db": "0.21.0",
    "telemetry/shared_metrics/metrics.sqlite3": "0.20.1 0.21.1",
}


def expected_members(home, target, release):
    for path, milestones in STORES.items():
        if home != "root" and (path.startswith("kanban") or path == "shared-state.db"):
            continue
        if path in ("cron/executions.db", "cron/notepad.db") and index_of(release) < index_of("0.21.3"):
            continue
        if target in milestones.split():
            yield path


@pytest.fixture(scope='module')
def snapshots():
    return json.loads((DATA / 'manifest.json').read_bytes())['stages']


@pytest.mark.parametrize("seed,release", [(seed, t) for i, seed in enumerate(RELEASES) for t in RELEASES[i:]])
def test_stage(seed, release, tmp_path, groups, snapshots):
    root = stage(seed, release, tmp_path)
    before = tree(root)
    result = detect(discover(root))
    assert tree(root) == before
    expected, changed = groups[release]
    assert result.allowed and not result.unknown, (result.too_new, result.below_floor, result.unknown)
    assert index_of(result.start) <= index_of(release)
    assert result.start == expected, (seed, release, changed)
    assert result.floor == expected
    # Check that applying the base lineage's partition to *this* lineage is
    # justified; for a fresh seed there is no incoming pair to compare.
    if after := successor(release):
        if after in BACKUP.targets or any(c.target == after for c in COLUMNS):
            different = bool(compare(root, seed, after, data=['**']))
        else:
            # Without masks the verified canonical dump hash is already exact.
            lineage = snapshots[seed]
            different = lineage[release]['snapshot_sha256'] != lineage[after]['snapshot_sha256']
        assert different == (groups[after][0] == after), (seed, release, after)
    for migration in migrations.MIGRATIONS:
        target = migration.target
        reached = index_of(target) <= index_of(release)
        for marker in migration.markers:
            key = f"{target}:{marker.id}"
            if not reached:
                assert not result.has(key), key
            for home in ("root", "profile:fixture"):
                paths = {d.path for d in result.data if d.home == home and key in d.markers}
                if marker.datum:
                    assert paths == ({marker.datum} if reached else set()), (home, key)
                else:
                    # No aggregate success hiding a negative on a sibling. Optional
                    # families absent in a stage must yield no phantom members.
                    physical = {p for p in paths if "#" not in p}
                    assert physical == (set(expected_members(home, target, release)) if reached else set()), (
                        home,
                        key,
                        physical,
                    )
    for d in result.data:
        if d.level:
            assert index_of(d.level) <= index_of(release), d
        if "#" in d.path:
            assert d.level == max(
                (r for r in ("0.21.0", "0.22.1", "0.23.1") if index_of(r) <= index_of(release)), key=index_of
            )
