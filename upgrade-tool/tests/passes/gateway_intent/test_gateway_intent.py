import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import harness
import pytest

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine import api
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import run
from hermes_upgrade.passes import plan
from hermes_upgrade.passes.api import Registry
from hermes_upgrade.passes.gateway_intent import BINDING, VARIANTS
from hermes_upgrade.passes.machine import Machine

PASS = "gateway-intent"
TARGETS = tuple(t for t, passes in plan.PLANS.items() if PASS in passes)
PAIRS = [pair for target in TARGETS for pair in harness.pass_pairs(PASS, target)]
# The DRIVER never called this pass (no clear preflight / no selected slot): use every stage.
assert not PAIRS
PAIRS = [pair for target in TARGETS for pair in harness.pairs(target)]

def _image(root: Path) -> dict:
    return {k: v for k, v in harness.snapshot(root).items() if k.partition("/")[0] != ".upgrade"}


def execute(root: Path, target: str, *, machine: Machine | None = None, owed=()) -> list[bool]:
    binding = BINDING if machine is None else replace(BINDING, machine=machine)
    planned = {t: {PASS: plan.PLANS[t][PASS]} for t in TARGETS}
    only = Registry(planned, plan.PASSES, {PASS: binding}, VARIANTS)
    migration = api.Migration(RELEASES[RELEASES.index(target) - 1], target, only.steps(target))
    reporter = Mock(spec=api.Reporter)
    installation = discover(root)
    result = run(installation, [migration], reporter=reporter, evidence=detect(installation))
    assert result.completed == result.total == 1
    assert tuple((o.kind, o.message) for o in result.owed) == tuple(owed)
    return [c.kwargs["skipped"] for c in reporter.step_finished.call_args_list]


def _inputs(root: Path) -> None:
    # Legacy intent without desired_state, root and named: the shape the boot folds (G02).
    (root / "gateway_state.json").write_text(json.dumps({"gateway_state": "running", "pid": 7}))
    named = root / "profiles" / "work"
    named.mkdir(parents=True)
    legacy = {"gateway_state": "draining", "desired_state": None}
    (named / "gateway_state.json").write_text(json.dumps(legacy))


@pytest.mark.parametrize("target", TARGETS)
def test_release_inputs_are_left_for_hermes(tmp_path: Path, target: str) -> None:
    """Persists desired_state for the selected s6 slot (G02).

    The decision needs facts the installation does not hold.
    """
    root = tmp_path / "home"
    root.mkdir()
    _inputs(root)
    before = _image(root)
    assert set(execute(root, target)) == {True}
    assert _image(root) == before
    assert 'desired_state' not in json.loads((root / 'gateway_state.json').read_text())


@pytest.mark.parametrize("pair", PAIRS)
def test_golden(pair: harness.Pair, tmp_path: Path) -> None:
    root = harness.stage(pair.lineage, pair.from_release, tmp_path / "source")
    before = _image(root)
    assert set(execute(root, pair.to_release)) == {True}
    assert _image(root) == before


def test_later_stages_through_final_release(tmp_path: Path) -> None:
    def seed(name: str) -> int:
        return RELEASES.index(name.removeprefix("fresh-"))

    lineages = sorted({p.lineage for p in PAIRS}, key=seed)
    chosen = [lineages[0], lineages[len(lineages) // 2], lineages[-1]]
    assert len(set(chosen)) == 3
    for lineage in chosen:
        stages = [p for p in PAIRS if p.lineage == lineage]
        root = harness.stage(lineage, stages[0].from_release, tmp_path / lineage)
        before = _image(root)
        for p in stages:
            assert set(execute(root, p.to_release)) == {True}
        assert stages[-1].to_release == RELEASES[-1]
        assert _image(root) == before
