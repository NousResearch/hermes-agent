"""Version 32 enters here; search settlement still advances in 500-ID windows."""

from contextlib import closing
from dataclasses import replace
from pathlib import Path
from sqlite3 import connect

import harness
import pytest
from harness import CATALOGUE
from test_0_22_6 import _files, _previous, migration
from test_0_22_6 import test_created as check_created
from test_0_22_6 import test_recovery as check_recovery
from test_state_open import ENGINE, execute

from hermes_upgrade import RELEASES
from hermes_upgrade.passes import plan
from hermes_upgrade.passes.api import Registry
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.state_open import BINDING, VARIANTS

TARGETS = ("0.22.5", "0.22.4", "0.22.3")
OWNED = [
    harness.Owned("cache/schema_columns.json"),
    harness.Owned(
        "state.db",
        objects=[
            "sessions",
            "idx_session_admissions_cron_request",
            "idx_sessions_local_created_started",
            "messages_transcript_revision_update",
        ],
        tables=["schema_version"],
        columns={"sessions": ["transcript_revision"]},
        pragmas=["*"],
        metadata=True,
    ),
]


@pytest.mark.parametrize("lineage,before,after", [p for t in TARGETS for p in harness.pairs(t)])
def test_golden(tmp_path: Path, lineage: str, before: str, after: str) -> None:
    root = harness.stage(lineage, before, tmp_path)
    move = migration(before, after)
    result = execute(root, move)
    assert all(result) == (after != "0.22.3")
    harness.assert_owned_matches(root, lineage, after, owned=OWNED)
    harness.assert_rest_untouched(root, lineage, before, owned=[*OWNED, *ENGINE])
    files = _files(root)
    assert all(execute(root, move))
    assert _files(root) == files


@pytest.mark.parametrize(
    "target,lineage,release",
    [
        (target, lineage, release)
        for target in TARGETS
        for lineage in ("0.20.0", "0.22.3", "fresh-0.21.1")
        for release in RELEASES[RELEASES.index(target) :]
    ],
)
def test_later(tmp_path: Path, target: str, lineage: str, release: str) -> None:
    root = harness.stage(lineage, release, tmp_path)
    files = _files(root)
    assert all(execute(root, migration(_previous(target), target)))
    assert _files(root) == files


@pytest.mark.parametrize("target", TARGETS)
def test_created(tmp_path: Path, target: str) -> None:
    check_created(tmp_path, target)


@pytest.mark.parametrize("target", TARGETS)
def test_recovery(tmp_path: Path, target: str) -> None:
    check_recovery(tmp_path, target)


@pytest.mark.parametrize("mount,expected", [("nfs", "wal"), ("9p", "delete")])
def test_early_network_mount_still_attempts_wal(tmp_path: Path, mount: str, expected: str) -> None:
    target = "0.22.5"
    host = replace(Machine.current(), sqlite_version=(3, 54, 1), mount_type=lambda _: mount)
    binding = replace(BINDING, machine=host)
    only = Registry(plan.PLANS, plan.PASSES, {"state-open": binding}, VARIANTS, **CATALOGUE)
    move = replace(migration(_previous(target), target), steps=only.steps(target))
    assert execute(tmp_path, move) == [False]
    with closing(connect(tmp_path / "state.db")) as db:
        assert db.execute("PRAGMA journal_mode").fetchone() == (expected,)
