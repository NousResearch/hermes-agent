import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import harness
import pytest

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine import api
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import recover, run
from hermes_upgrade.passes import plan
from hermes_upgrade.passes.acp_cwd import BINDING, VARIANTS
from hermes_upgrade.passes.api import Registry

PASS = "acp-cwd"
TARGETS = tuple(t for t, passes in plan.PLANS.items() if PASS in passes)
ENGINE = [harness.Owned(".upgrade"), harness.Owned(".upgrade/**")]


def execute(root: Path, target: str) -> list[bool]:
    only = Registry({target: {PASS: plan.PLANS[target][PASS]}}, plan.PASSES, {PASS: BINDING}, VARIANTS)
    migration = api.Migration(RELEASES[RELEASES.index(target) - 1], target, only.steps(target))
    reporter = Mock(spec=api.Reporter)
    installation = discover(root)
    result = run(installation, [migration], reporter=reporter, evidence=detect(installation))
    assert result.completed == result.total == 1
    assert not result.owed
    return [c.kwargs["skipped"] for c in reporter.step_finished.call_args_list]


def _stores(root: Path) -> list[Path]:
    return sorted(root.rglob("state.db"))


def _ownership(ids: set[str]) -> list[harness.Owned]:
    # The sole direct write is cwd on eligible ACP rows; there is no DDL or file metadata write.
    return [harness.Owned(
        "state.db", columns={"sessions": ["cwd"]}, rows={"sessions": lambda r: r["id"] in ids},
    )]


def _assert_no_acp(root: Path) -> None:
    for path in _stores(root):
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            assert db.execute("SELECT 1 FROM sessions WHERE source='acp' LIMIT 1").fetchone() is None


@pytest.mark.parametrize("pair", [pair for target in TARGETS for pair in harness.pass_pairs(PASS, target)])
def test_golden(pair: harness.Pair, tmp_path: Path) -> None:
    # The source already has all three input columns. Both stages carry zero ACP sessions,
    # so no state-open changes are needed for this isolated no-op comparison (DRIVER.md:658,
    # 1668,2337; COVERAGE.md:182). Test the settled target's trigger separately below.
    root = harness.stage(pair.lineage, pair.from_release, tmp_path / "source")
    _assert_no_acp(root)
    settled = harness.expected(pair.lineage, pair.to_release)
    for entry in settled.values():
        sessions = entry.get("tables", {}).get("sessions", {}).get("rows", ())
        assert all(r["source"] != "acp" for r in sessions)
    owned = _ownership(set())
    assert execute(root, pair.to_release) == [True] * len(discover(root).homes)
    harness.assert_owned_matches(root, pair.lineage, pair.to_release, owned=owned)
    harness.assert_rest_untouched(root, pair.lineage, pair.from_release, owned=[*owned, *ENGINE])
    # Bound the snapshot cache while walking the corpus; each parameter uses both releases.
    harness.expected.cache_clear()


def _prepare(root: Path, target: str) -> None:
    # Hand-built on the settled target schema (including the release's own revision trigger).
    # New rows are installation data for this experiment, not purported golden witnesses.
    with closing(sqlite3.connect(root / "state.db", isolation_level=None)) as db:
        db.executemany(
            "INSERT INTO sessions(id,source,started_at,cwd,model_config) VALUES (?,?,0,?,?)",
            [
                ("acp-repair", "acp", None, '{"cwd":"offline/known"}'),
                ("acp-retain", "acp", " ", '{"cwd":"offline/ignored"}'),
                ("cli-retain", "cli", None, '{"cwd":"offline/ignored"}'),
            ],
        )


def _compare_handbuilt(root: Path, before: dict, target: str) -> None:
    actual = harness.snapshot(root)
    writes = _ownership({"acp-repair"})
    expected = before
    db = expected["state.db"]["tables"]
    next(r for r in db["sessions"]["rows"] if r["id"] == "acp-repair")["cwd"] = "offline/known"
    if RELEASES.index(target) >= RELEASES.index("0.23.6"):
        # v0.23.6 _schema_ddl.py:466-493 increments the one revision row on a changed cwd.
        key = "sessions_list_revision"
        bumped = next(r for r in db["state_meta"]["rows"] if r["key"] == key)
        bumped["value"] = str(int(bumped["value"]) + 1)
        writes.append(harness.Owned("state.db", rows={"state_meta": lambda r: r["key"] == key}))
    owned = [*writes, *ENGINE]
    missing = [
        d for path in actual.keys() | expected.keys()
        for d in harness.changes(path, actual.get(path), expected.get(path), "")
    ]
    owned_errors = [mine.format() for d in missing if (mine := d.partition(writes)[0])]
    rest_errors = [d.format() for d in missing if d.partition(owned)[1]]
    assert owned_errors == []
    assert rest_errors == []


@pytest.mark.parametrize("target", TARGETS)
def test_settles_eligible_rows_on_each_targets_actual_schema(target: str, tmp_path: Path) -> None:
    root = harness.stage(f"fresh-{target}", target, tmp_path)
    _prepare(root, target)
    before = harness.snapshot(root)
    assert execute(root, target) == [False]
    _compare_handbuilt(root, before, target)
    assert execute(root, target) == [True]


@pytest.mark.parametrize("lineage", ["0.20.0", "0.21.4", "fresh-0.21.4"])
@pytest.mark.parametrize("release", TARGETS)
def test_level_and_second_run_skip(release: str, lineage: str, tmp_path: Path) -> None:
    root = harness.stage(lineage, release, tmp_path)
    paths = _stores(root)
    earlier = TARGETS[0]
    stats = [(p.read_bytes(), p.stat().st_mtime_ns) for p in paths]
    assert execute(root, earlier) == [True] * len(discover(root).homes)
    assert [(p.read_bytes(), p.stat().st_mtime_ns) for p in paths] == stats


def test_absent_store_is_not_created(tmp_path: Path) -> None:
    assert execute(tmp_path, "0.21.4") == [True]
    assert not list(tmp_path.glob("state.db*"))


def test_later_evidence_vetoes_even_unsettled_row(tmp_path: Path) -> None:
    target = "1.0.2"
    root = harness.stage(f"fresh-{target}", target, tmp_path)
    _prepare(root, target)
    path = root / "state.db"
    before = path.read_bytes(), path.stat().st_mtime_ns
    assert discover(root).homes
    assert detect(discover(root)).later_than("root", "state.db", "0.21.4")
    assert execute(root, "0.21.4") == [True]
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before


@pytest.mark.parametrize("trigger_present", [True, False])
def test_list_revision_is_owned_by_the_release_trigger(tmp_path: Path, trigger_present: bool) -> None:
    target = "1.0.2"
    root = harness.stage(f"fresh-{target}", target, tmp_path)
    _prepare(root, target)
    path = root / "state.db"
    lookup = "SELECT value FROM state_meta WHERE key='sessions_list_revision'"
    with closing(sqlite3.connect(path, isolation_level=None)) as db:
        db.execute("INSERT INTO sessions(id,source,started_at,model_config) VALUES ('second','acp',0,?)",
                   ('{"cwd":"second/path"}',))
        if not trigger_present:
            db.execute("DROP TRIGGER sessions_list_revision_update")
        before = int(db.execute(lookup).fetchone()[0])
    assert execute(root, target) == [False]
    with closing(sqlite3.connect(path.as_uri() + "?immutable=1", uri=True)) as db:
        assert int(db.execute(lookup).fetchone()[0]) == before + (2 if trigger_present else 0)
        assert db.execute("SELECT cwd FROM sessions WHERE id='second'").fetchone() == ("second/path",)
    assert execute(root, target) == [True]


def test_refused_update_reports_one_ended_slot_and_can_be_retried(tmp_path: Path) -> None:
    target = "1.0.2"
    root = harness.stage(f"fresh-{target}", target, tmp_path)
    _prepare(root, target)
    path = root / "state.db"
    with closing(sqlite3.connect(path, isolation_level=None)) as db:
        db.execute("""CREATE TRIGGER test_refusal BEFORE UPDATE OF cwd ON sessions BEGIN
            SELECT RAISE(FAIL, 'refuse ACP promotion'); END""")
    only = Registry({target: {PASS: plan.PLANS[target][PASS]}}, plan.PASSES, {PASS: BINDING}, VARIANTS)
    migration = api.Migration("1.0.1", target, only.steps(target))
    for _ in range(2):
        installation = discover(root)
        result = run(
            installation, [migration], reporter=Mock(spec=api.Reporter), evidence=detect(installation),
        )
        assert result.completed == 1
        (entry,) = result.owed
        assert entry.kind == "damaged" and "sessions-acp-cwd" in entry.message
        assert "IntegrityError" in entry.message and "refuse ACP promotion" not in entry.message
    with closing(sqlite3.connect(path, isolation_level=None)) as db:
        assert db.execute("SELECT cwd FROM sessions WHERE id='acp-repair'").fetchone() == (None,)
        db.execute("DROP TRIGGER test_refusal")
    assert execute(root, target) == [False]
    assert execute(root, target) == [True]


def test_recovers_cwd_and_trigger_effect_after_commit_intent(tmp_path: Path) -> None:
    target = "1.0.2"
    root = harness.stage(f"fresh-{target}", target, tmp_path)
    _prepare(root, target)
    before = harness.snapshot(root)
    child = subprocess.run(
        [sys.executable, "-c", "from test_acp_cwd import execute, Path, sys; "
         "execute(Path(sys.argv[1]), sys.argv[2])", str(root), target],
        cwd=Path(__file__).parent,
        capture_output=True,
        timeout=30,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "golden"),
             "HERMES_UPGRADE_CRASH_IN_OP": "0"},
    )
    assert child.returncode == 70, child.stderr
    recovered = recover(discover(root), reporter=Mock(spec=api.Reporter))
    assert recovered and recovered.outcome == "completed"
    _compare_handbuilt(root, before, target)
    assert execute(root, target) == [True]
