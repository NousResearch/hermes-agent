"""The Windows install + update E2E matrix: one job per journey, every test in exactly one job."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from _pytest.mark.expression import Expression

from scripts.ci.windows_journeys import plan
from scripts.run_tests.split import fixture_groups

_REPO = Path(__file__).resolve().parents[2]
_SUITE = _REPO / "tests/e2e/core/windows_update"


def _tests(path: Path) -> dict[str, set[str]]:
    """test name -> the module-scoped fixtures defined in the file that it requests."""
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    fixtures = {n.name for n in tree.body if isinstance(n, ast.FunctionDef) and any(
        "fixture" in ast.unparse(d) and "module" in ast.unparse(d) for d in n.decorator_list)}
    return {n.name: {a.arg for a in n.args.args} & fixtures for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name.startswith("test")}


def _selects(keyword: str, test: str, file: str) -> bool:
    """pytest's -k: a case-insensitive substring of the item's name or a parent's name."""
    if not keyword:
        return True
    names = (test, file, "windows_update", "core", "e2e", "tests")
    return Expression.compile(keyword).evaluate(lambda s, **_: any(s.lower() in n.lower() for n in names))


def test_every_journey_test_runs_in_exactly_one_job_that_sets_up_only_its_journey():
    shards = plan(_SUITE)
    assert len({s["id"] for s in shards}) == len(shards), "artifact ids collide"
    for path in sorted(_SUITE.glob("test_*.py")):
        jobs = [s for s in shards if s["file"] == path.name]
        assert jobs, f"{path.name}: no job"
        for test, wanted in _tests(path).items():
            runs = [s for s in jobs if _selects(s["keyword"], test, path.name)]
            assert len(runs) == 1, f"{path.name}::{test} runs in {len(runs)} jobs: {[s['name'] for s in runs]}"
            if runs[0]["keyword"]:
                assert wanted <= set(runs[0]["fixtures"].split()), (test, runs[0])
        for job in jobs:  # a job's fixtures are exactly what its tests request: one install each
            used = set().union(*(w for t, w in _tests(path).items() if _selects(job["keyword"], t, path.name)))
            assert not job["keyword"] or used == set(job["fixtures"].split()), job


@pytest.mark.parametrize(("name", "groups"), [
    ("test_crash_cells.py", 3), ("test_upgrade_over_old_gateway.py", 2), ("test_update_lock_tree.py", 2),
    ("test_fresh_install_update.py", 0),
])
def test_independent_journeys_of_one_file_get_their_own_jobs(name, groups):
    assert len(fixture_groups((_SUITE / name).read_text(encoding="utf-8-sig"))) == groups


_TWO_JOURNEYS = '''
import pytest

@pytest.fixture(scope="module")
def first():
    return 1

@pytest.fixture(scope="module")
def second():
    return 2

def test_a(first): ...
def test_b(second): ...
def test_plain(): ...
'''


def test_a_test_without_a_journey_rides_with_the_first_one():
    groups = fixture_groups(_TWO_JOURNEYS)
    assert [g.fixtures for g in groups] == [("first",), ("second",)]
    assert groups[0].keyword == "test_a or test_plain"
    assert groups[1].keyword == "not (test_a or test_plain)"


def test_one_journey_keeps_the_file_whole():
    assert fixture_groups(_TWO_JOURNEYS.replace("(second)", "(first)")) == []
