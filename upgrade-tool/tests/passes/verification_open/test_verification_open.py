import os
import shutil
import sqlite3
import stat
from contextlib import closing
from unittest.mock import Mock

import harness
import pytest

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Migration, Reporter
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import run
from hermes_upgrade.passes import plan, registry, verification_open
from hermes_upgrade.routines.verification_schema import VARIANTS

PASS = "verification-open"
TARGETS = tuple(t for t, passes in plan.PLANS.items() if PASS in passes)


def _assert_skipped(root, target):
    source = RELEASES[RELEASES.index(target) - 1]
    (step,) = [s for s in registry.migration(source, target).steps if s.id == PASS]
    installation = discover(root)
    reporter = Mock(spec=Reporter)
    result = run(installation, [Migration(source, target, (step,))],
                 reporter=reporter, evidence=detect(installation))
    assert result.completed == 1 and not result.owed
    assert reporter.step_finished.call_args.kwargs["skipped"]


def _image(path):
    if not os.path.lexists(path):
        return None
    info = path.lstat()
    payload = path.readlink() if path.is_symlink() else path.read_bytes()
    return payload, info.st_ino, info.st_mtime_ns, stat.S_IMODE(info.st_mode)


def _family(root):
    return {p.relative_to(root).as_posix(): _image(p) for home in (root, *root.glob('profiles/*'))
            for p in home.glob('verification_evidence.db*')}


def test_provenance_records_the_two_gate_changes():
    groups = verification_open.BINDING.groups
    assert groups['0.21.2'][0].source.startswith('v2026.9.11:')
    assert groups['0.23.2'][0].source.startswith('v0.23.2:')


def test_forced_no_write_action_raises():
    with closing(sqlite3.connect(':memory:')) as db:
        for variant in VARIANTS:
            assert variant.run is not None
            with pytest.raises(AssertionError, match='no-write slot'):
                variant.run(db, Mock())


@pytest.mark.parametrize("pair", [p for target in TARGETS for p in harness.pairs(target, 'fresh')])
def test_fresh_golden_ledger_stays_absent(tmp_path, pair):
    root = harness.stage(pair.lineage, pair.from_release, tmp_path)
    assert not _family(root)
    reference = harness.expected(pair.lineage, pair.to_release)
    assert not any(key.rsplit('/', 1)[-1].startswith('verification_evidence.db') for key in reference)
    _assert_skipped(root, pair.to_release)
    assert not _family(root)
    harness.expected.cache_clear()


@pytest.mark.parametrize("pair", [p for target in TARGETS for p in harness.pass_pairs(PASS, target)])
def test_golden_ledger_is_untouched(tmp_path, pair):
    root = harness.stage(pair.lineage, pair.from_release, tmp_path)
    before = _family(root)
    assert before
    _assert_skipped(root, pair.to_release)
    assert _family(root) == before
    # DRIVER exercises the opener; the unconditional version REPLACE changes
    # target bytes even at version 1. Compare its result logically, not as an idle start.
    owned = [harness.Owned('verification_evidence.db'), harness.Owned('profiles/*/verification_evidence.db')]
    harness.assert_owned_matches(root, pair.lineage, pair.to_release, owned=owned)
    harness.assert_rest_untouched(root, pair.lineage, pair.from_release,
                                  owned=[*owned, harness.Owned(".upgrade"), harness.Owned(".upgrade/**")])
    harness.expected.cache_clear()


@pytest.mark.parametrize("target", ["0.20.1", "0.22.2", "1.0.2"])
def test_oldest_ledger_with_extension_survives_two_runs(tmp_path, target):
    path = tmp_path / "verification_evidence.db"
    # v2026.8.13 agent/verification_evidence.py:101-150, plus an opaque field.
    with closing(sqlite3.connect(path, isolation_level=None)) as db:
        db.executescript("""
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE verification_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL,
                session_id TEXT NOT NULL, cwd TEXT NOT NULL, root TEXT NOT NULL,
                command TEXT NOT NULL, canonical_command TEXT NOT NULL, kind TEXT NOT NULL,
                scope TEXT NOT NULL, status TEXT NOT NULL, exit_code INTEGER NOT NULL,
                output_summary TEXT NOT NULL, extension BLOB
            );
            CREATE TABLE verification_state (
                session_id TEXT NOT NULL, root TEXT NOT NULL, last_event_id INTEGER,
                last_edit_at TEXT, changed_paths_json TEXT NOT NULL DEFAULT '[]',
                PRIMARY KEY (session_id, root)
            );
            CREATE INDEX idx_verification_events_session_root
                ON verification_events(session_id, root, id DESC);
            INSERT INTO meta VALUES ('schema_version', '1');
            INSERT INTO verification_events VALUES (1,'2026-01-01','s','/p','/p','check',
                'check','verify','full','passed',0,'ok',x'0012');
            INSERT INTO verification_state VALUES ('s','/p',1,NULL,'[]');
        """)
    before = _image(path)
    for _ in range(2):
        _assert_skipped(tmp_path, target)
        assert _image(path) == before


@pytest.mark.parametrize('target', ['0.20.1', '0.22.1', '1.0.2'])
@pytest.mark.parametrize('kind', ['wal', 'link', 'profile', 'empty', 'not-db', 'absent'])
def test_ledger_family_identity(tmp_path, target, kind):
    root = tmp_path
    home = root / 'profiles' / 'local' if kind == 'profile' else root
    home.mkdir(parents=True, exist_ok=True)
    (home / 'config.yaml').write_text('agent: {verify_on_stop: true}\n')
    path = home / 'verification_evidence.db'
    referent = root / 'linked.db'
    if kind == 'wal':
        with closing(sqlite3.connect(path, isolation_level=None)) as db:
            assert db.execute('PRAGMA journal_mode=WAL').fetchone() == ('wal',)
            db.execute('PRAGMA wal_autocheckpoint=0')
            db.execute('CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)')
            db.execute("INSERT INTO meta VALUES ('schema_version','1')")
            for ext in ('', '-wal', '-shm'):
                shutil.copyfile(str(path) + ext, root / ('pending' + ext))
        for ext in ('', '-wal', '-shm'):
            (root / ('pending' + ext)).replace(root / (path.name + ext))
    elif kind == 'link':
        referent.write_bytes(b'opaque')
        try:
            path.symlink_to(referent.name)
        except OSError:
            pytest.skip('no symlink support')
    elif kind in {'empty', 'not-db'}:
        path.write_bytes(b'' if kind == 'empty' else b'not SQLite')
    elif kind == 'profile':
        with closing(sqlite3.connect(path, isolation_level=None)) as db:
            db.execute('CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)')
    if kind != 'link':
        for member in home.glob(path.name + '*'):
            member.chmod(0o640)
    before = _family(root), _image(referent)
    for _ in range(2):
        _assert_skipped(root, target)
        assert (_family(root), _image(referent)) == before


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("existing", [False, True])
def test_plain_start_leaves_verification_ledger_to_permitted_use(tmp_path, target, existing):
    path = tmp_path / "verification_evidence.db"
    (tmp_path / "config.yaml").write_text("agent: {verify_on_stop: true}\n", encoding="utf-8")
    if existing:
        with closing(sqlite3.connect(path, isolation_level=None)) as db:
            db.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            db.execute("INSERT INTO meta VALUES ('unknown-extension', 'keep')")
    before = _image(path)
    for _ in range(2):
        _assert_skipped(tmp_path, target)
        assert _image(path) == before
