import hashlib
import os
import shutil
import sqlite3
import stat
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
from hermes_upgrade.passes import launch, registry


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


def execute(root, target, *, dependency: bool | None = True):
    with pytest.MonkeyPatch.context() as patch:
        if dependency is not None:
            patch.setattr("hermes_upgrade.passes.responses_open_memory.api_dependency_available",
                          lambda target, home, machine: dependency, raising=False)
        return _execute(root, target)


def _execute(root, target):
    m = registry.migration(RELEASES[RELEASES.index(target) - 1], target)
    (step,) = [s for s in m.steps if s.id == "responses-open"]
    installation = discover(root)
    reporter = Mock(spec=api.Reporter)
    result = run(
        installation,
        [api.Migration(m.source, target, (step,))],
        reporter=reporter,
        evidence=detect(installation),
    )
    return reporter.step_finished.call_args.kwargs["skipped"], result.owed


def _launch(root):
    (root / "sessions").mkdir(exist_ok=True)
    (root / "sessions/sessions.json").write_text(
        '{"route":{"session_key":"route","session_id":"s",'
        '"created_at":"2026-01-01T00:00:00","updated_at":"2026-01-01T00:00:00"}}',
        encoding="utf-8",
    )


@pytest.mark.parametrize("target", ["0.20.1", "0.22.2", "1.0.2"])
@pytest.mark.parametrize("dependency", [False, None])
def test_unproved_adapter_dependency_never_creates_store(tmp_path, target, dependency):
    _launch(tmp_path)
    (tmp_path / "config.yaml").write_text("platforms: {api_server: {enabled: true}}\n", encoding="utf-8")
    assert execute(tmp_path, target, dependency=dependency) == (True, ())
    assert not (tmp_path / "response_store.db").exists()


def _wal_family(root):
    _launch(root)
    (root / "config.yaml").write_text("platforms: {api_server: {enabled: true}}\n", encoding="utf-8")
    (root / ".env").write_text("API_SERVER_KEY=synthetic-fixture-only\n", encoding="utf-8")
    assert execute(root, "1.0.2") == (False, ())
    path = root / "response_store.db"
    with closing(sqlite3.connect(path, isolation_level=None)) as db:
        assert db.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        db.execute("PRAGMA wal_autocheckpoint=0")
        db.execute("INSERT INTO responses VALUES ('uncheckpointed','{}',0)")
        for suffix in ("", "-wal", "-shm"):
            shutil.copyfile(str(path) + suffix, str(root / "pending") + suffix)
    family = tuple(Path(str(path) + suffix) for suffix in ("", "-wal", "-shm"))
    for suffix, member in zip(("", "-wal", "-shm"), family, strict=True):
        (root / ("pending" + suffix)).replace(member)
        member.chmod(0o644)
    return family


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX store modes")
def test_mode_only_open_keeps_and_tightens_surviving_sidecars(tmp_path):
    family = _wal_family(tmp_path)
    before = [(p.read_bytes(), p.stat().st_ino, p.stat().st_mtime_ns) for p in family]
    assert execute(tmp_path, "1.0.2") == (False, ())
    for path, image in zip(family, before, strict=True):
        assert (path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns) == image
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert execute(tmp_path, "1.0.2") == (True, ())


@pytest.mark.skipif(sys.platform != "linux", reason="Linux user namespace fixture")
def test_foreign_sidecar_does_not_prevent_other_family_modes(tmp_path):
    unshare, setpriv = shutil.which("unshare"), shutil.which("setpriv")
    if not unshare or not setpriv:
        pytest.skip("needs unshare and setpriv")
    namespace = [unshare, "--user", "--map-auto", "--map-root-user"]
    probe = subprocess.run([*namespace, "true"], capture_output=True, timeout=15)
    if probe.returncode:
        pytest.skip("no subordinate UID namespace")
    path, wal, shm = _wal_family(tmp_path)
    before = [(p.read_bytes(), p.stat().st_ino, p.stat().st_mtime_ns) for p in (path, wal, shm)]
    try:
        child = subprocess.run(
            [*namespace, "sh", "-c", 'chown 1 "$1" && shift && exec "$@"', "sh", str(wal),
             setpriv, "--bounding-set=-fowner", sys.executable, "-c", "\n".join((
                 "from test_responses_open import authored_environment, execute, launch, Path, sys",
                 "launch._authored_env = authored_environment",
                 "root = Path(sys.argv[1])",
                 "try: (root / 'response_store.db-wal').chmod(0o600)",
                 "except PermissionError: pass",
                 "else: raise AssertionError('chmod must really fail for this WAL')",
                 "assert execute(root, '1.0.2') == (False, ())",
                 "assert execute(root, '1.0.2') == (True, ())",
             )), str(tmp_path)],
            cwd=Path(__file__).parent, capture_output=True, timeout=30,
            env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "golden")},
        )
        assert child.returncode == 0, child.stderr
        for p, image, mode in zip((path, wal, shm), before, (0o600, 0o644, 0o600), strict=True):
            assert (p.read_bytes(), p.stat().st_ino, p.stat().st_mtime_ns) == image
            assert stat.S_IMODE(p.stat().st_mode) == mode
    finally:
        wal.unlink(missing_ok=True)


@pytest.mark.parametrize("target", RELEASES[1:])
def test_local_constructor_requires_usable_key(tmp_path, target):
    _launch(tmp_path)
    path = tmp_path / "response_store.db"
    env = tmp_path / ".env"
    env.write_text("API_SERVER_KEY=your_api_key_here\n", encoding="utf-8")
    assert execute(tmp_path, target) == (True, ())
    assert not path.exists()
    env.write_text("API_SERVER_KEY=synthetic-fixture-only\n", encoding="utf-8")
    assert execute(tmp_path, target) == (False, ())
    with closing(sqlite3.connect(path.as_uri() + "?immutable=1", uri=True)) as db:
        names = {r[0] for r in db.execute("SELECT name FROM sqlite_schema WHERE type='table'")}
        want = {"responses", "conversations"}
        if RELEASES.index(target) >= RELEASES.index("0.22.1"):
            want |= {"response_keys", "response_admissions", "response_output_order"}
        assert names == want
        assert [
            db.execute(f"PRAGMA {p}").fetchone()[0] for p in ("application_id", "user_version", "page_size")
        ] == [
            0,
            0,
            4096,
        ]
    before = path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns
    assert execute(tmp_path, target) == (True, ())
    assert (path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns) == before


@pytest.mark.parametrize("target", ["0.20.1", "0.21.7", "0.22.2"])
def test_explicit_constructor_precedes_key_and_port_checks(tmp_path, target):
    _launch(tmp_path)
    (tmp_path / "config.yaml").write_text(
        "platforms: {api_server: {enabled: true, extra: {key: short, port: invalid}}}\n",
        encoding="utf-8",
    )
    assert execute(tmp_path, target) == (False, ())
    assert (tmp_path / "response_store.db").is_file()


@pytest.mark.parametrize("existing", [False, True])
def test_invalid_raw_config_does_not_authorize_open_or_journal_change(tmp_path, existing):
    _launch(tmp_path)
    (tmp_path / ".env").write_text("API_SERVER_KEY=synthetic-fixture-only\n", encoding="utf-8")
    (tmp_path / "config.yaml").write_text("gateway: [\n", encoding="utf-8")
    path = tmp_path / "response_store.db"
    if existing:
        with closing(sqlite3.connect(path, isolation_level=None)) as db:
            db.execute("CREATE TABLE responses(response_id TEXT PRIMARY KEY, data TEXT, accessed_at REAL)")
        assert execute(tmp_path, "0.20.1") == (False, ())  # independent additive DDL
        assert path.read_bytes()[18:20] == b"\x01\x01"
    else:
        assert execute(tmp_path, "0.20.1") == (True, ())
        assert not path.exists()


def test_lowercase_expansion_does_not_make_short_key_usable(tmp_path):
    _launch(tmp_path)
    (tmp_path / ".env").write_text(f"API_SERVER_KEY={'İ' * 8}\n", encoding="utf-8")
    assert execute(tmp_path, "1.0.2") == (True, ())
    assert not (tmp_path / "response_store.db").exists()


@pytest.mark.parametrize("pair", [p for t in RELEASES[1:] for p in harness.pass_pairs("responses-open", t)])
def test_golden(pair, tmp_path):
    root = harness.stage(pair.lineage, pair.from_release, tmp_path)
    execute(root, pair.to_release)
    owned = [harness.Owned("response_store.db")]
    harness.assert_owned_matches(root, pair.lineage, pair.to_release, owned=owned)
    harness.assert_rest_untouched(
        root,
        pair.lineage,
        pair.from_release,
        owned=[
            *owned,
            harness.Owned(".upgrade"),
            harness.Owned(".upgrade/**"),
        ],
    )
    harness.expected.cache_clear()


def _seed(root):
    _launch(root)
    (root / ".env").write_text("API_SERVER_KEY=synthetic-fixture-only\n", encoding="utf-8")
    with closing(sqlite3.connect(root / "state.db", isolation_level=None)) as canon:
        canon.executescript("""
            CREATE TABLE session_admissions (admission_id TEXT, status TEXT);
            CREATE TABLE state_meta (key TEXT PRIMARY KEY, value TEXT);
            INSERT INTO session_admissions VALUES ('done','terminal'), ('queued','queued');
            INSERT INTO state_meta VALUES ('gateway.terminal_admission.v1.retired','');
        """)
    with closing(sqlite3.connect(root / "response_store.db", isolation_level=None)) as db:
        db.executescript("""
            CREATE TABLE responses (response_id TEXT PRIMARY KEY,
                data TEXT NOT NULL, accessed_at REAL NOT NULL);
            CREATE TABLE response_keys (request_key TEXT PRIMARY KEY, fingerprint TEXT NOT NULL,
                created_at INTEGER NOT NULL, custom TEXT);
            CREATE TABLE response_admissions (request_key TEXT PRIMARY KEY, admission_id TEXT NOT NULL);
            INSERT INTO responses VALUES ('replay','{"response":{"id":"real"}}',0),
                ('empty','{"response":{}}',0), ('false','{"response":false}',0),
                ('invalid','invalid',0), ('null','{"response":null}',0);
            INSERT INTO response_keys VALUES ('replay','x',1,'preserved'), ('empty','x',2,'preserved'),
                ('false','x',3,'preserved'), ('invalid','x',4,'preserved'), ('null','x',5,'preserved'),
                ('terminal','x',6,'preserved'), ('retired','x',7,'preserved'), ('queued','x',8,'preserved');
            INSERT INTO response_admissions VALUES ('replay','done'), ('terminal','done'),
                ('retired','retired'), ('queued','queued');
        """)


def _check(root):
    path = root / "response_store.db"
    with closing(sqlite3.connect(path.as_uri() + "?immutable=1", uri=True)) as db:
        rows = {
            r[0]: r[1:]
            for r in db.execute("SELECT request_key,settled_at,response_id,custom FROM response_keys")
        }
    assert rows["replay"][0] > 1 and rows["replay"][1] == "real"
    for key in ("empty", "false"):
        assert rows[key][:2] == (rows["replay"][0], None)
    for key, stamp in (("terminal", 6), ("retired", 7)):
        assert rows[key][:2] == (stamp, "resp_" + hashlib.sha256(key.encode()).hexdigest()[:28])
    for key in ("invalid", "null", "queued"):
        assert rows[key][:2] == (None, None)
    assert {r[2] for r in rows.values()} == {"preserved"}


@pytest.mark.parametrize("target", RELEASES[RELEASES.index("0.22.1") :])
def test_settlement_uses_replay_first_then_same_home_canonical_state(tmp_path, target):
    _seed(tmp_path)
    canon = (tmp_path / "state.db").read_bytes()
    assert execute(tmp_path, target) == (False, ())
    _check(tmp_path)
    assert (tmp_path / "state.db").read_bytes() == canon
    assert execute(tmp_path, target) == (True, ())


def test_existing_store_without_persisted_startup_still_settles(tmp_path):
    _seed(tmp_path)
    (tmp_path / ".env").unlink()
    assert execute(tmp_path, "1.0.2", dependency=None) == (False, ())
    _check(tmp_path)
    assert execute(tmp_path, "1.0.2") == (True, ())


def test_later_store_preserved(tmp_path):
    _seed(tmp_path)
    assert execute(tmp_path, "1.0.2") == (False, ())
    path = tmp_path / "response_store.db"
    before = path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns
    assert execute(tmp_path, "0.20.1") == (True, ())
    assert (path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns) == before


def test_recovery_after_response_store_publish(tmp_path):
    _seed(tmp_path)
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            "from test_responses_open import authored_environment,execute,launch,Path,sys; "
            "launch._authored_env = authored_environment; execute(Path(sys.argv[1]),'1.0.2')",
            str(tmp_path),
        ],
        cwd=Path(__file__).parent,
        capture_output=True,
        timeout=30,
        env={
            **os.environ,
            "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "golden"),
            "HERMES_UPGRADE_CRASH_IN_OP": "0",
        },
    )
    assert child.returncode == 70, child.stderr
    result = recover(discover(tmp_path), reporter=Mock(spec=api.Reporter))
    assert result and result.outcome == "completed" and not result.owed
    _check(tmp_path)
    assert execute(tmp_path, "1.0.2") == (True, ())
