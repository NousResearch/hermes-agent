from unittest.mock import Mock

import pytest

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes.api import PassState, StopMember
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.skills_stock_memory import Memory
from hermes_upgrade.routines.skills_clean_bundled_provenance import VARIANTS, inventory


def state(target, home):
    return PassState(
        target,
        home,
        "skills/.bundled_manifest",
        Memory(),
        Mock(spec=StepContext),
        Mock(spec=Machine, family="linux"),
    )


@pytest.mark.parametrize("variant", VARIANTS, ids=lambda v: v.since)
def test_projection(variant):
    home = Mock(spec=HomeView)
    home.glob.return_value = []
    home.is_dir.return_value = True
    home.iterdir.return_value = ["skills/.archive/retired"]
    work = {"arxiv": "x", "gone": "q", "retired": "r"}
    target = "0.20.1" if variant.since == "0.20.0" else variant.since
    assert variant.pending(work, state(target, home))
    variant.run(work, state(target, home))
    expected = {"arxiv": "x"}
    if target == "0.21.6":
        expected["retired"] = "r"
    assert work == expected
    for settled in (work, {}):
        before = settled.copy()
        assert not variant.pending(settled, state(target, home))
        second = state(target, home)
        variant.run(settled, second)
        assert not second.extra.changed and settled == before


@pytest.mark.parametrize("target,keep", [("0.21.1", True), ("0.21.2", False)])
def test_inventory_changes_inside_cell(target, keep):
    work = {"rss-feeds": "x"}
    VARIANTS[2].run(work, state(target, Mock(spec=HomeView)))
    assert bool(work) is keep


def test_no_inventory(monkeypatch):
    monkeypatch.setitem(inventory.STOCK, "0.20.1", frozenset())
    work = {"gone": "x"}
    with pytest.raises(StopMember):
        VARIANTS[0].run(work, state("0.20.1", Mock(spec=HomeView)))
    assert work == {"gone": "x"}


def test_reader_fallback_and_scan_failure():
    home = Mock(spec=HomeView)
    home.location.return_value = "/home/example"
    home.glob.return_value = ["skills/old/SKILL.md"]
    home.read_prefix.side_effect = PermissionError
    home.is_dir.return_value = False
    work = {"old": "x"}
    variant = VARIANTS[-1]
    assert not variant.pending(work, state("1.0.2", home))
    home.glob.side_effect = PermissionError
    assert variant.pending(work, state("1.0.2", home))
    with pytest.raises(StopMember):
        variant.run(work, state("1.0.2", home))
    assert work == {"old": "x"}
