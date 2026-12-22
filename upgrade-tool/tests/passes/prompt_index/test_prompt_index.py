"""The golden driver explicitly builds prompts. Offline, the whole cache belongs to FROM."""

import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import harness
import pytest

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import Datum, detect
from hermes_upgrade.engine import api
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import recover, run, session
from hermes_upgrade.passes import plan, registry
from hermes_upgrade.passes.api import Registry
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.prompt_index import BINDING, VARIANTS

PASS = "prompt-index"
CACHE = ".skills_prompt_snapshot.json"
TARGETS = RELEASES[1:]
ONLY = Registry(
    {t: {PASS: plan.PLANS[t][PASS]} for t in TARGETS},
    plan.PASSES,
    {PASS: replace(BINDING, machine=replace(Machine.current(), umask=0o077))},
    VARIANTS,
)
ENGINE = [harness.Owned(".upgrade"), harness.Owned(".upgrade/**")]


def execute(root, targets, *, held=False, later=False):
    installation = discover(root)
    evidence = detect(installation)
    if later:
        datum = Datum("root", CACHE, "known", "1.0.2", None, ())
        evidence = replace(evidence, data=(datum, *(d for d in evidence.data if d.key != datum.key)))
    guard = api.Hold("test", lambda home: "held" if home.profile == "held" else None)
    migrations = [
        api.Migration(RELEASES[TARGETS.index(t)], t, ONLY.steps(t), holds=(guard,) if held else ())
        for t in targets
    ]
    reporter = Mock(spec=api.Reporter)
    result = run(installation, migrations, reporter=reporter, evidence=evidence)
    assert [item.kind for item in result.owed] == (["held"] if held else [])
    calls = reporter.step_finished.call_args_list
    assert len(calls) == len(installation.homes) * len(targets)
    assert all(c.kwargs["skipped"] for c in calls)


def images(root):
    return {
        p: (p.read_bytes(), p.stat().st_mode, p.stat().st_mtime_ns)
        for name in (CACHE, "SKILL.md")
        for p in root.rglob(name)
    }


@pytest.mark.parametrize("target", TARGETS)
def test_offline(tmp_path, target):
    assert PASS in registry.coverage()[target].implemented_passes
    root = tmp_path / "home"
    # Old, corrupt, stale, future, absent and matching empty-tree envelopes.
    cases = {
        "": b'{"version":2,"manifest":{},"skills":[],"category_descriptions":{}}',
        "held": b"{",
        "bad": b"not json",
        "stale": b'{"version":4,"manifest":{"gone":[1,2]},"skills":[]}',
        "future": b'{"version":99}',
        "missing": None,
        "empty": b'{"version":5,"manifest":{},"skills":[]}',
    }
    for name, data in cases.items():
        home = root / "profiles" / name if name else root
        (home / "skills").mkdir(parents=True)
        (home / "config.yaml").write_bytes(b"{}")
        if data is not None:
            (home / CACHE).write_bytes(data)
            (home / CACHE).chmod(0o640)
        if name != "empty":
            (home / "skills/example").mkdir()
            (home / "skills/example/SKILL.md").write_bytes(b"---\nname: example\n---\nExample")
    assert len(discover(root).homes) == len(cases)
    before = images(root)
    for _ in range(2):
        execute(root, [target], held=True)
        assert images(root) == before


def test_false_later_evidence(tmp_path):
    (tmp_path / CACHE).write_bytes(b"[")
    before = images(tmp_path)
    execute(tmp_path, ["0.20.1"], later=True)
    assert images(tmp_path) == before


def compare(root, lineage, source, target):
    harness.assert_owned_matches(root, lineage, target, owned=[])
    harness.assert_rest_untouched(root, lineage, source, owned=ENGINE)


@pytest.mark.parametrize("lineage,source,target", [p for t in TARGETS for p in harness.pass_pairs(PASS, t)])
def test_golden(tmp_path, lineage, source, target):
    with TemporaryDirectory(dir=tmp_path) as dest:
        root = harness.stage(lineage, source, Path(dest))
        before = images(root)
        execute(root, [target])
        try:
            compare(root, lineage, source, target)
        finally:
            # Do not keep full golden trees for the entire chain in the harness cache.
            harness.expected.cache_clear()
        execute(root, [target])
        assert images(root) == before


@pytest.mark.parametrize("stage", TARGETS)
@pytest.mark.parametrize("lineage", ["0.20.0", "fresh-0.20.0", "0.20.1"])
def test_later(tmp_path, lineage, stage):
    with TemporaryDirectory(dir=tmp_path) as dest:
        root = harness.stage(lineage, stage, Path(dest))
        before = images(root)
        installation = discover(root)
        chain = [
            api.Migration(RELEASES[i], t, ONLY.steps(t))
            for i, t in enumerate(TARGETS[: RELEASES.index(stage)])
        ]
        # All earlier targets on the same pristine image. No migration journal to date the next probe.
        with session(installation, create=False) as reader:
            plans = reader.plan(chain, evidence=detect(installation))
        assert len(plans) == len(chain)
        for migration in plans:
            assert len(migration.units) == len(installation.homes)
            assert all(unit.reason in {"not-needed", "level"} for unit in migration.units)
        assert images(root) == before


def test_recovery(tmp_path):
    lineage, source, target = "0.20.0", "0.21.5", "0.21.6"
    root = harness.stage(lineage, source, tmp_path)
    before = images(root)
    # Empty operation list: crash on COMMIT_INTENT itself, following BEGIN, one STEP_DONE
    # per home, and VERIFIED. There is no rename on which to use CRASH_IN_OP.
    child = subprocess.run(
        [sys.executable, "-c", "from test_prompt_index import execute,Path,sys; "
         "execute(Path(sys.argv[1]), [sys.argv[2]])", str(root), target],
        cwd=Path(__file__).parent,
        capture_output=True,
        env={
            **os.environ,
            "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "golden"),
            "HERMES_UPGRADE_CRASH_AFTER": str(3 + len(discover(root).homes)),
        },
    )
    assert child.returncode == 70, child.stderr
    recovered = recover(discover(root), reporter=Mock(spec=api.Reporter))
    assert recovered and recovered.outcome == "completed"
    compare(root, lineage, source, target)
    assert images(root) == before
