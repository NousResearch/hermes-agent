"""Execution ledger startup, isolated from recovery and scheduling."""

import os
import sqlite3
import stat
import subprocess
import sys
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path
from unittest.mock import Mock

import harness
import pytest

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Migration, Reporter
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import recover, run
from hermes_upgrade.passes import plan
from hermes_upgrade.passes.api import Registry
from hermes_upgrade.passes.machine import Machine

PASS = "executions-open"
KEY = "cron/executions.db"
TARGETS = (
    "0.20.1",
    "0.20.2",
    "0.20.3",
    "0.20.4",
    "0.20.5",
    "0.20.6",
    "0.21.0",
    "0.21.1",
    "0.21.2",
    "0.21.3",
    "0.21.4",
    "0.21.5",
    *RELEASES[RELEASES.index("0.21.6") :],
)


def migration(
    before: str, after: str, *, version: tuple[int, ...] = (3, 53, 0), umask: int = 0o022, mount: str = "ext4"
) -> Migration:
    from hermes_upgrade.passes.executions_open import BINDING, VARIANTS

    machine = replace(Machine.current(), sqlite_version=version, mount_type=lambda _: mount, umask=umask)
    only = Registry(plan.PLANS, plan.PASSES, {PASS: replace(BINDING, machine=machine)}, VARIANTS)
    return Migration(before, after, only.steps(after))


def execute(
    root: Path,
    before: str,
    after: str,
    *,
    version: tuple[int, ...] = (3, 53, 0),
    umask: int = 0o022,
    mount: str = "ext4",
) -> list[bool]:
    reporter = Mock(spec=Reporter)
    installation = discover(root)
    result = run(
        installation,
        [migration(before, after, version=version, umask=umask, mount=mount)],
        reporter=reporter,
        evidence=detect(installation),
    )
    assert not result.owed
    return [call.kwargs["skipped"] for call in reporter.step_finished.call_args_list]


OWNED = [
    harness.Owned(
        KEY,
        objects=[
            "executions",
            "idx_executions_job_claimed",
            "idx_executions_status_claimed",
            "sqlite_autoindex_executions_1",
        ],
        pragmas=["journal_mode"],
    )
]
INCIDENTS = harness.Owned(
    KEY,
    objects=[
        "cron_incidents",
        "idx_cron_incidents_job",
        "idx_cron_incidents_state",
        "sqlite_autoindex_cron_incidents_1",
    ],
)
ENGINE = [harness.Owned(".upgrade"), harness.Owned(".upgrade/**")]


@dataclass(frozen=True)
class ExecutionCells(harness.Owned):
    home_id: str = "root"

    def includes(self, d, column=""):
        return d.home == self.home_id and super().includes(d, column)


@pytest.mark.parametrize("lineage,before,after", [p for t in TARGETS for p in harness.pass_pairs(PASS, t)])
def test_golden(tmp_path: Path, lineage: str, before: str, after: str) -> None:
    root = harness.stage(lineage, before, tmp_path / "input")
    execute(root, before, after)
    owned = pair_cells(lineage, before, after)
    harness.assert_owned_matches(root, lineage, after, owned=owned)
    harness.assert_rest_untouched(root, lineage, before, owned=[*owned, *ENGINE])
    assert all(execute(root, before, after))


def pair_cells(lineage, before, after):
    source, target = (harness.expected(lineage, release) for release in (before, after))
    grants = []
    names = set(OWNED[0].objects or ()) | set(INCIDENTS.objects or ()) | {"idx_executions_occurrence"}
    additions = {
        "executions": (
            "handoff_pending",
            "handoff_started_at",
            "scheduled_instant",
            "delivery_outcome",
            "progress_at",
        ),
        "cron_incidents": ("alerted_at",),
    }
    for path in target:
        if not (path == KEY or (path.startswith("profiles/") and path.endswith("/" + KEY))):
            continue
        old, new = source.get(path, {}), target[path]
        if "sqlite_master" not in new:
            continue
        a, b = ({row["name"]: row for row in e.get("sqlite_master", [])} for e in (old, new))
        objects = sorted(name for name in names if a.get(name) != b.get(name))
        columns = {}
        for table, fields in additions.items():
            sql_old = (a.get(table) or {}).get("sql", "")
            sql_new = (b.get(table) or {}).get("sql", "")
            columns[table] = [column for column in fields if column not in sql_old and column in sql_new]
        pragmas = (
            ["journal_mode"]
            if old.get("pragmas", {}).get("journal_mode") != new["pragmas"]["journal_mode"]
            else []
        )
        home_id = "root" if path == KEY else f"profile:{path.split('/')[1]}"
        grants.append(
            ExecutionCells(
                KEY,
                objects=objects,
                columns=columns,
                pragmas=pragmas,
                metadata="sqlite_master" not in old,
                home_id=home_id,
            )
        )
    return grants


@pytest.mark.parametrize("zero_byte", [False, True])
@pytest.mark.parametrize("version,journal", [((3, 53, 0), "wal"), ((3, 50, 4), "delete")])
def test_empty_store_recovers_schema(
    tmp_path: Path, zero_byte: bool, version: tuple[int, ...], journal: str
) -> None:
    path = tmp_path / KEY
    path.parent.mkdir()
    if zero_byte:
        path.touch()
    else:
        with closing(sqlite3.connect(path)) as db:
            db.execute("PRAGMA user_version=0")
    assert execute(tmp_path, "0.20.0", "0.20.1", version=version) == [False]

    with path.open("rb") as handle:
        assert handle.read(20)[18:20] == (b"\x02\x02" if journal == "wal" else b"\x01\x01")
    with closing(sqlite3.connect(path.as_uri() + "?immutable=1", uri=True)) as db:
        assert db.execute("PRAGMA page_size").fetchone() == (4096,)
        assert db.execute("PRAGMA user_version").fetchone() == (0,)
        assert db.execute("PRAGMA application_id").fetchone() == (0,)
        assert db.execute("SELECT count(*) FROM executions").fetchone() == (0,)
        indexes = dict(
            db.execute("SELECT name, sql FROM sqlite_schema WHERE type='index' AND sql IS NOT NULL")
        )
        assert indexes == {
            "idx_executions_job_claimed": "CREATE INDEX idx_executions_job_claimed "
            "ON executions(job_id, claimed_at DESC, id DESC)",
            "idx_executions_status_claimed": "CREATE INDEX idx_executions_status_claimed "
            "ON executions(status, claimed_at DESC, id DESC)",
        }
        assert not db.execute("SELECT 1 FROM sqlite_schema WHERE name='cron_incidents'").fetchone()
    assert execute(tmp_path, "0.20.0", "0.20.1", version=version) == [True]


def test_configured_delete_does_not_downgrade_existing_wal(tmp_path: Path) -> None:
    path = tmp_path / KEY
    path.parent.mkdir()
    path.touch()
    (tmp_path / "config.yaml").write_text("database:\n  journal_mode: DELETE\n", encoding="utf-8")
    assert execute(tmp_path, "0.20.0", "0.20.1") == [False]
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        assert db.execute("PRAGMA journal_mode").fetchone() == ("delete",)
        assert db.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        db.execute("DROP INDEX idx_executions_job_claimed")
    assert execute(tmp_path, "0.20.0", "0.20.1") == [False]
    with path.open("rb") as handle:
        assert handle.read(20)[18:20] == b"\x02\x02"
    assert execute(tmp_path, "0.20.0", "0.20.1") == [True]


@pytest.mark.parametrize("old_mode", [0o600, 0o640])
def test_modes(tmp_path: Path, old_mode: int) -> None:
    path = tmp_path / KEY
    path.parent.mkdir(mode=0o751)
    path.parent.chmod(0o751)
    path.touch(mode=old_mode)
    path.chmod(old_mode)
    assert execute(tmp_path, "0.20.0", "0.20.1", umask=0o077) == [False]
    assert (tmp_path / "cron").stat().st_mode & 0o777 == 0o751
    assert stat.S_IMODE(path.stat().st_mode) == old_mode


@pytest.mark.parametrize(
    "before,target,mount,config,journal",
    [
        ("0.23.0", "0.23.1", "nfs4", None, "wal"),
        ("0.23.1", "0.23.2", "nfs4", None, "delete"),
        ("0.23.1", "0.23.2", "nfs4", "database: {journal_mode: WAL}", "wal"),
        ("0.23.1", "0.23.2", "nfs4", "database: [", "delete"),
        ("0.23.1", "0.23.2", "virtiofs", "database: {journal_mode: WAL}", "delete"),
    ],
)
def test_mount_policy(
    tmp_path: Path, before: str, target: str, mount: str, config: str | None, journal: str
) -> None:
    path = tmp_path / KEY
    path.parent.mkdir()
    path.touch()
    if config is not None:
        (tmp_path / "config.yaml").write_text(config, encoding="utf-8")
    assert execute(tmp_path, before, target, mount=mount) == [False]
    with (tmp_path / KEY).open("rb") as handle:
        assert handle.read(20)[18:20] == (b"\x02\x02" if journal == "wal" else b"\x01\x01")
    assert execute(tmp_path, before, target, mount=mount) == [True]


@pytest.mark.parametrize("root_ledger", [False, True])
def test_no_ledger_for_unestablished_home(tmp_path: Path, root_ledger: bool) -> None:
    profile = tmp_path / "profiles" / "named"
    profile.mkdir(parents=True)
    if root_ledger:
        path = tmp_path / KEY
        path.parent.mkdir()
        path.touch()
    assert execute(tmp_path, "0.20.5", "0.20.6", umask=0o027) == [not root_ledger, True]
    assert not (profile / "cron").exists()
    assert (tmp_path / "cron").exists() is root_ledger
    if root_ledger:
        with closing(sqlite3.connect(tmp_path / KEY)) as db:
            assert db.execute("SELECT count(*) FROM cron_incidents").fetchone() == (0,)


def test_admitted_ancestor_uses_creation_umask(tmp_path, monkeypatch):
    from hermes_upgrade.passes import executions_open

    # Exercise the branch reserved for the future launch resolver, not the current gate.
    monkeypatch.setattr(executions_open, "_scheduler_start_established", lambda *_: True)
    assert execute(tmp_path, "0.20.0", "0.20.1", umask=0o027) == [False]
    assert stat.S_IMODE((tmp_path / "cron").stat().st_mode) == 0o750


@pytest.mark.parametrize("before,target", [("0.20.0", "0.20.1"), ("0.21.0", "0.21.1"), ("0.22.5", "0.22.6")])
@pytest.mark.parametrize("lineage", ["0.20.0", "fresh-0.20.0", "fresh-0.20.1"])
@pytest.mark.parametrize("release", RELEASES[1:])
def test_later(tmp_path: Path, lineage: str, release: str, before: str, target: str) -> None:
    if RELEASES.index(release) < RELEASES.index(target):
        pytest.skip("not a later-stage input")
    root = harness.stage(lineage, release, tmp_path)
    paths = list(root.rglob("executions.db"))
    fingerprint = [(path.read_bytes(), path.stat().st_mtime_ns, path.stat().st_ino) for path in paths]
    assert execute(root, before, target) == [True] * len(discover(root).homes)
    assert [(path.read_bytes(), path.stat().st_mtime_ns, path.stat().st_ino) for path in paths] == fingerprint


@pytest.mark.parametrize(
    "hook,point", [("HERMES_UPGRADE_CRASH_IN_OP", "0"), ("HERMES_UPGRADE_CRASH_AFTER", "5")]
)
def test_recovery(tmp_path: Path, hook: str, point: str) -> None:
    root = harness.stage("0.20.5", "0.20.5", tmp_path / "input")
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            "from test_open import execute,Path,sys; execute(Path(sys.argv[1]), '0.20.5', '0.20.6')",
            str(root),
        ],
        cwd=Path(__file__).parent,
        capture_output=True,
        timeout=30,
        env={
            **os.environ,
            "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "golden"),
            hook: point,
        },
    )
    assert child.returncode == 70, child.stderr
    result = recover(discover(root), reporter=Mock(spec=Reporter))
    assert result and result.outcome == ("completed" if hook.endswith("IN_OP") else "rolled-back")
    if result.outcome == "rolled-back":
        harness.assert_rest_untouched(root, "0.20.5", "0.20.5", owned=ENGINE)
        execute(root, "0.20.5", "0.20.6")
    owned = [*OWNED, INCIDENTS]
    harness.assert_owned_matches(root, "0.20.5", "0.20.6", owned=owned)
    harness.assert_rest_untouched(root, "0.20.5", "0.20.5", owned=[*owned, *ENGINE])
