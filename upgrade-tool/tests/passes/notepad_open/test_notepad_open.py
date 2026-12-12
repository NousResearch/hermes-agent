import sqlite3
from contextlib import closing
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from unittest.mock import Mock

import harness
import pytest

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Migration, Reporter
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import run
from hermes_upgrade.passes import plan
from hermes_upgrade.passes.api import Registry
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.notepad_open import BINDING, VARIANTS
from hermes_upgrade.passes.notepad_open_memory import KEY

PASS = "notepad-open"


def apply(root: Path, before: str, after: str, *, authorized=False):
    machine = replace(Machine.current(), sqlite_version=(3, 54, 1), managed_file=lambda _: None)
    binding = replace(BINDING, machine=machine, admit=(lambda *_: True) if authorized else BINDING.admit)
    registry = Registry(plan.PLANS, plan.PASSES, {PASS: binding}, VARIANTS)
    installation = discover(root)
    reporter = Mock(spec=Reporter)
    result = run(
        installation,
        [Migration(before, after, registry.steps(after))],
        reporter=reporter,
        evidence=detect(installation),
    )
    assert not result.owed
    return [c.kwargs["skipped"] for c in reporter.step_finished.call_args_list]


@pytest.mark.parametrize("before,after", list(pairwise(RELEASES)))
def test_absent(tmp_path, before, after):
    assert apply(tmp_path, before, after) == [True]
    assert not (tmp_path / "cron").exists()


@pytest.mark.parametrize(
    "lineage,before,after",
    [p for t in RELEASES[1:] for p in harness.pass_pairs(PASS, t)],
)
def test_golden(tmp_path, lineage, before, after):
    root = harness.stage(lineage, before, tmp_path)
    apply(root, before, after)
    # All carried reference notepads already have the declaration; a new reference store
    # reflects note traffic, not this pass.
    owned = []
    harness.assert_owned_matches(root, lineage, after, owned=owned)
    harness.assert_rest_untouched(
        root, lineage, before, owned=[*owned, harness.Owned(".upgrade"), harness.Owned(".upgrade/**")]
    )
    stores = list(root.rglob("notepad.db"))
    images = [(p.read_bytes(), p.stat().st_ino, p.stat().st_mtime_ns) for p in stores]
    assert all(apply(root, before, after))
    assert images == [(p.read_bytes(), p.stat().st_ino, p.stat().st_mtime_ns) for p in stores]


def test_existing_blank_is_initialized(tmp_path, monkeypatch):
    path = tmp_path / KEY
    path.parent.mkdir()
    path.touch()
    path.chmod(0o640)
    assert apply(tmp_path, "0.20.0", "0.20.1") == [True]
    assert path.read_bytes() == b""
    connect = sqlite3.connect
    trace = []

    def traced(*args, **kwargs):
        db = connect(*args, **kwargs)
        db.set_trace_callback(trace.append)
        return db

    monkeypatch.setattr(sqlite3, "connect", traced)
    assert apply(tmp_path, "0.20.0", "0.20.1", authorized=True) == [False]
    assert "PRAGMA busy_timeout=5000" in trace  # v2026.8.13:cron/notepad.py:50
    assert path.stat().st_mode & 0o777 == 0o640
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        fields = list(db.execute("PRAGMA table_info(cron_notepad)"))
        assert [(r[1], r[2], r[3], r[5]) for r in fields] == [
            ("job_id", "TEXT", 1, 1),
            ("key", "TEXT", 1, 2),
            ("value", "TEXT", 1, 0),
            ("updated_at", "TEXT", 1, 0),
        ]
        db.execute("INSERT INTO cron_notepad VALUES ('job','key','value','yesterday')")
    saved = path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns
    assert apply(tmp_path, "0.20.0", "0.20.1") == [True]
    assert (path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns) == saved
