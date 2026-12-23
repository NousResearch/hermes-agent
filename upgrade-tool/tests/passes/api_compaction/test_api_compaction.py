import json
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
from hermes_upgrade.lib import envfile
from hermes_upgrade.passes import launch, plan
from hermes_upgrade.passes.api import Registry
from hermes_upgrade.passes.api_compaction import BINDING, VARIANTS

PASS = "api-compaction"
TARGETS = tuple(t for t, passes in plan.PLANS.items() if PASS in passes)
ENGINE = [harness.Owned(".upgrade"), harness.Owned(".upgrade/**")]
ONLY = Registry({t: {PASS: plan.PLANS[t][PASS]} for t in TARGETS}, plan.PASSES, {PASS: BINDING}, VARIANTS)
OLD = '{"api_turn_v1":{"history":[]},"é":"snow"}'
NEW = '{"api_turn_v1":{"history":null},"text":null,"é":"snow"}'



def authored_environment(home, target, machine):
    # The shared launch reader decides the start (gateway.md "Launch premise"). From 1.0.1 its listener
    # veto needs the launch home's authored environment, which production still leaves unknown; read
    # the fixture's .env layer exactly as tests/passes/test_launch.py does (child processes too).
    if not home.is_file('.env'):
        return {}
    return {entry.name: entry.resolved for entry in envfile.bindings(home.read_bytes('.env'), target)
            if entry.resolved is not None}


@pytest.fixture(autouse=True)
def authored_env(monkeypatch):
    monkeypatch.setattr(launch, '_authored_env', authored_environment)


def execute(root: Path, target: str, *, s21: bool = False) -> list[bool]:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("hermes_upgrade.passes.responses_open_memory.api_dependency_available",
                      lambda target, home, machine: True)
        return _execute(root, target, s21=s21)


def _execute(root: Path, target: str, *, s21: bool) -> list[bool]:
    migration = api.Migration(RELEASES[RELEASES.index(target) - 1], target, ONLY.steps(target))
    reporter = Mock(spec=api.Reporter)
    installation = discover(root)
    result = run(installation, [migration], reporter=reporter, evidence=detect(installation))
    assert result.completed == result.total == 1
    if s21:
        (entry,) = result.owed
        assert entry.kind == "damaged" and entry.message.startswith("S21:")
    else:
        assert not result.owed
    return [c.kwargs["skipped"] for c in reporter.step_finished.call_args_list]


def owned(ids: set[str]) -> list[harness.Owned]:
    return [harness.Owned(
        "state.db", columns={"session_admissions": ["payload_json"]},
        rows={"session_admissions": lambda r: r["admission_id"] in ids},
    )]


def _terminal_api_rows(snapshot: dict) -> list[dict]:
    return [row for e in snapshot.values() for row in e.get("tables", {}).get("session_admissions", {}).get(
        "rows", (),
    ) if row["status"] == "terminal" and row["principal_id"] == "api"]


@pytest.mark.parametrize("pair", [p for t in TARGETS for p in harness.pass_pairs(PASS, t)])
def test_golden(pair: harness.Pair, tmp_path: Path) -> None:
    # DRIVER directly invokes the sweeper after state-open. These pairs contain no candidate
    # rows in either stage: the owned reset is empty, even when SOURCE lacks the table.
    source = harness.expected(pair.lineage, pair.from_release)
    target = harness.expected(pair.lineage, pair.to_release)
    assert not _terminal_api_rows(source)
    assert not _terminal_api_rows(target)
    ownership = owned(set())
    root = harness.stage(pair.lineage, pair.to_release, tmp_path / "input")
    harness.assert_owned_matches(root, pair.lineage, pair.from_release, owned=ownership)
    assert execute(root, pair.to_release) == [True] * len(discover(root).homes)
    harness.assert_owned_matches(root, pair.lineage, pair.to_release, owned=ownership)
    harness.assert_rest_untouched(root, pair.lineage, pair.to_release, owned=[*ownership, *ENGINE])
    # On a real source, also prove no unrelated datum (including admissions schema) is created.
    source_root = harness.stage(pair.lineage, pair.from_release, tmp_path / "source")
    assert execute(source_root, pair.to_release) == [True] * len(discover(source_root).homes)
    harness.assert_rest_untouched(source_root, pair.lineage, pair.from_release, owned=ENGINE)
    harness.expected.cache_clear()


def _seed(home: Path) -> None:
    # Tagged admissions table: v0.22.1 hermes_state_common.py:511-527;
    # v1.0.2 persistence/sqlite/_schema_ddl.py:321-337. Inputs use real FK and unique keys.
    with closing(sqlite3.connect(home / "state.db", isolation_level=None)) as db:
        db.execute("INSERT INTO sessions(id,source,started_at) VALUES ('api-seed','api_server',0)")
        db.executemany(
            "INSERT INTO session_admissions(admission_id,principal_id,status,target_session_id,request_id,"
            "lineage_json,payload_json,payload_digest,intent)"
            " VALUES (?,?,?,'api-seed',?,'[]',?,'proof','queue')",
            [("change", "api", "terminal", "plain", OLD),
             ("response", "api", "terminal", "responses:keep", OLD),
             ("queued", "api", "queued", "later", OLD),
             ("foreign", "native", "terminal", "native", OLD)],
        )


def _launch(home: Path, intent: str = "running") -> None:
    (home / "gateway_state.json").write_text(json.dumps({"desired_state": intent}), encoding="utf-8")
    if intent == "running":
        (home / "sessions").mkdir(exist_ok=True)
        (home / "sessions/sessions.json").write_text(json.dumps({"route": {
            "session_key": "route", "session_id": "s",
            "created_at": "2026-01-01T00:00:00", "updated_at": "2026-01-01T00:00:00",
        }}), encoding="utf-8")


def _publication(home: Path, *, served=(), parked=(), generation=1) -> None:
    # v0.22.1 gateway/status.py:1124-1155; v1.0.2 gateway/run_adapters.py:1115-1128.
    (home / "gateway_state.json").write_text(json.dumps({
        "pid": 101, "start_time": 1,
        "platforms": {"api_server": {
            "state": "connected", "writer_pid": 101, "writer_start_time": generation,
        }},
        "served_profiles": list(served), "parked_profiles": dict.fromkeys(parked, "not serving"),
    }), encoding="utf-8")


def _payloads_match(root: Path, before: dict, *, profile: str = "state.db") -> None:
    actual = harness.snapshot(root)
    rows = before[profile]["tables"]["session_admissions"]["rows"]
    next(r for r in rows if r["admission_id"] == "change")["payload_json"] = NEW
    differences = [d for path in actual.keys() | before.keys()
                   for d in harness.changes(path, actual.get(path), before.get(path), "")]
    ownership = owned({"change"})
    assert not [p.format() for d in differences if (p := d.partition(ownership)[0])]
    assert not [p.format() for d in differences if (p := d.partition([*ownership, *ENGINE])[1])]


@pytest.mark.parametrize("target", TARGETS)
def test_settled_schema_with_persisted_api_enablement(target: str, tmp_path: Path) -> None:
    root = harness.stage(f"fresh-{target}", target, tmp_path)
    _seed(root)
    _launch(root)
    (root / ".env").write_text("API_SERVER_KEY=synthetic-fixture-only\n", encoding="utf-8")
    before = harness.snapshot(root)
    assert execute(root, target) == [False]
    _payloads_match(root, before)
    assert execute(root, target) == [True]


@pytest.mark.parametrize("config", [None, "platforms: {api_server: {enabled: false}}", "gateway: ["])
def test_stale_publication_does_not_authorize_sweep(tmp_path, config):
    target = "1.0.2"
    root = harness.stage(f"fresh-{target}", target, tmp_path)
    _seed(root)
    _publication(root)
    if config is not None:
        publication = json.loads((root / "gateway_state.json").read_text(encoding="utf-8"))
        publication["desired_state"] = "running"
        (root / "gateway_state.json").write_text(json.dumps(publication), encoding="utf-8")
        (root / ".env").write_text("API_SERVER_KEY=synthetic-fixture-only\n", encoding="utf-8")
        (root / "config.yaml").write_text(config, encoding="utf-8")
    state = root / "state.db"
    before = state.read_bytes(), state.stat().st_ino, state.stat().st_mtime_ns
    assert execute(root, target) == [True]
    assert (state.read_bytes(), state.stat().st_ino, state.stat().st_mtime_ns) == before


@pytest.mark.parametrize("block, expected", [
    ("gateway: {api_server: {enabled: true}}", [False]),
    ("gateway: {api_server: {enabled: false}}", [True]),
    ("gateway: {api_server: {extra: {key: short}}}", [True]),
])
def test_legacy_key_and_yaml_overlay_choose_actual_startup_gate(tmp_path, block, expected):
    target = "1.0.2"
    root = harness.stage(f"fresh-{target}", target, tmp_path)
    _seed(root)
    _launch(root)
    (root / "gateway.json").write_text(json.dumps({"platforms": {"api_server": {
        "enabled": True, "extra": {"key": "synthetic-fixture-only"},
    }}}), encoding="utf-8")
    (root / "config.yaml").write_text(block, encoding="utf-8")
    assert execute(root, target) == expected


@pytest.mark.parametrize("topology", ["explicit-multiplex", "implicit-multiplex", "supervised-named-only"])
def test_unproved_secondary_authority_is_untouched(tmp_path, topology):
    target = "1.0.2"
    root = harness.stage(f"fresh-{target}", target, tmp_path)
    (root / ".env").write_text("API_SERVER_KEY=synthetic-fixture-only\n", encoding="utf-8")
    _launch(root, "stopped" if topology == "supervised-named-only" else "running")
    if topology == "explicit-multiplex":
        (root / "config.yaml").write_text("multiplex_profiles: true\n", encoding="utf-8")
    _seed(root)
    for name in ("parked", "served"):
        profile = root / "profiles" / name
        profile.mkdir(parents=True, exist_ok=True)
        (profile / "state.db").write_bytes((root / "state.db").read_bytes())
    (root / "profiles/parked/gateway.parked").touch()
    if topology == "supervised-named-only":
        named = root / "profiles/served"
        _launch(named)
        (named / "config.yaml").write_text("gateway: {standalone: true}\n", encoding="utf-8")
    assert execute(root, target) == [topology == "supervised-named-only", True, True]


@pytest.mark.parametrize("port,expected", [("invalid", [False]), ("65536", [True])])
def test_publication_coerces_invalid_port_but_not_known_bind_veto(tmp_path, port, expected):
    target = "1.0.2"
    root = harness.stage(f"fresh-{target}", target, tmp_path)
    _seed(root)
    _launch(root)
    (root / ".env").write_text("API_SERVER_KEY=synthetic-fixture-only\n", encoding="utf-8")
    (root / "config.yaml").write_text(f"platforms: {{api_server: {{extra: {{port: {port}}}}}}}\n")
    assert execute(root, target) == expected


def test_partial_substitution_reports_s21_and_only_history_changes_once(tmp_path):
    target = "1.0.2"
    root = harness.stage(f"fresh-{target}", target, tmp_path)
    _seed(root)
    _launch(root)
    (root / ".env").write_text("API_SERVER_KEY=synthetic-fixture-only\n", encoding="utf-8")
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,eA=="}}
    digest = "2d711642b726b04401627ca9fbac32f5c8530fb1903cc4db02258717921a4881"
    payload = {"text": [image, image], "api_turn_v1": {"media": [{"sha256": digest}], "history": []}}
    path = root / "state.db"
    with closing(sqlite3.connect(path, isolation_level=None)) as db:
        db.execute("UPDATE session_admissions SET payload_json=? WHERE admission_id='change'",
                   (json.dumps(payload),))
    assert execute(root, target, s21=True) == [False]
    with closing(sqlite3.connect(path.as_uri() + "?immutable=1", uri=True)) as db:
        row = db.execute("SELECT payload_json FROM session_admissions WHERE admission_id='change'").fetchone()
        payload["api_turn_v1"]["history"] = None
        assert json.loads(row[0]) == payload
    before = path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns
    execute(root, target, s21=True)
    assert (path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns) == before


def test_newer_state_blocks_compaction_of_a_proven_candidate(tmp_path: Path) -> None:
    target = "1.0.2"
    root = harness.stage(f"fresh-{target}", target, tmp_path)
    _seed(root)
    _launch(root)
    (root / ".env").write_text("API_SERVER_KEY=synthetic-fixture-only\n", encoding="utf-8")
    store = root / "state.db"
    before = store.read_bytes(), store.stat().st_mtime_ns
    assert detect(discover(root)).later_than("root", "state.db", TARGETS[0])
    assert execute(root, TARGETS[0]) == [True]
    assert (store.read_bytes(), store.stat().st_mtime_ns) == before


def test_recovers_after_commit_intent(tmp_path: Path) -> None:
    target = "1.0.2"
    root = harness.stage(f"fresh-{target}", target, tmp_path)
    _seed(root)
    _launch(root)
    (root / ".env").write_text("API_SERVER_KEY=synthetic-fixture-only\n", encoding="utf-8")
    before = harness.snapshot(root)
    child = subprocess.run(
        [sys.executable, "-c",
         "from test_api_compaction import authored_environment, execute, launch, Path, sys; "
         "launch._authored_env = authored_environment; execute(Path(sys.argv[1]), sys.argv[2])",
         str(root), target],
        cwd=Path(__file__).parent,
        capture_output=True,
        timeout=30,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "golden"),
             "HERMES_UPGRADE_CRASH_IN_OP": "0"},
    )
    assert child.returncode == 70, child.stderr
    result = recover(discover(root), reporter=Mock(spec=api.Reporter))
    assert result and result.outcome == "completed"
    _payloads_match(root, before)
    assert execute(root, target) == [True]
