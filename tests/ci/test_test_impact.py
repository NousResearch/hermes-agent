"""Per-change test selection (scripts/ci/test_impact.py) and the local worker default."""

from __future__ import annotations

import subprocess
import textwrap
from pathlib import Path

from scripts import run_tests_parallel
from scripts.ci import test_impact

_TREE = {
    "pkg/__init__.py": "",
    "pkg/leaf.py": "VALUE = 1\n",
    "pkg/eager.py": "from pkg import leaf\n",
    "pkg/lazy.py": "def use():\n    from pkg.leaf import VALUE\n    return VALUE\n",
    "pkg/twice_lazy.py": "def use():\n    from pkg import lazy\n    return lazy\n",
    "pkg/other.py": "OTHER = 2\n",
    "pkg/data/table.json": "{}\n",
    "pkg/reader.py": "NAME = 'table.json'\n",
    "tests/__init__.py": "",
    "tests/test_eager.py": "import pkg.eager\n",
    "tests/test_lazy.py": "from pkg.lazy import use\n",
    "tests/test_twice_lazy.py": "from pkg.twice_lazy import use\n",
    "tests/test_patch_string.py": "from unittest import mock\nP = mock.patch('pkg.leaf.VALUE', 2)\n",
    "tests/test_other.py": "import pkg.other\n",
    "tests/test_reader.py": "import pkg.reader\n",
    "tests/sub/__init__.py": "",
    "tests/sub/conftest.py": "import pkg.other\n",
    "tests/sub/test_under_conftest.py": "def test_x():\n    pass\n",
    "loose.cfg": "x = 1\n",
}


def _repo(tmp_path: Path) -> Path:
    for rel, text in _TREE.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(textwrap.dedent(text), encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "-A"], cwd=tmp_path, check=True)
    return tmp_path


def test_selects_exactly_the_tests_that_reach_a_change(tmp_path):
    root = _repo(tmp_path)

    def picked(*changed: str) -> tuple[str | None, set[str]]:
        reason, tests, total = test_impact.select(list(changed), root=root)
        assert total == 7
        return reason, set(tests)

    # Module-level import, one lazy hop from the change, and a mock.patch string all reach it;
    # an unrelated test and a test past two lazy hops do not.
    assert picked("pkg/leaf.py") == (None, {
        "tests/test_eager.py", "tests/test_lazy.py", "tests/test_patch_string.py",
    })
    # A package __init__ runs before every module in it.
    assert picked("pkg/__init__.py")[1] >= {"tests/test_eager.py", "tests/test_lazy.py", "tests/test_other.py"}
    # A conftest selects every test under it; a changed test selects itself.
    assert picked("tests/sub/conftest.py") == (None, {"tests/sub/test_under_conftest.py"})
    assert picked("tests/test_other.py") == (None, {"tests/test_other.py"})
    # A data file maps to the code that names it; one nothing names runs everything.
    assert picked("pkg/data/table.json") == (None, {"tests/test_reader.py"})
    assert picked("loose.cfg")[0] == "no Python file names loose.cfg"
    # The harness and dependency manifests run everything; prose runs nothing.
    assert picked("tests/conftest.py")[0] is not None
    assert picked("pyproject.toml")[0] is not None
    assert picked("docs/notes.md") == (None, set())


def test_local_runs_cap_workers_and_ci_uses_every_cpu(monkeypatch):
    monkeypatch.setattr(run_tests_parallel.os, "cpu_count", lambda: 64)
    monkeypatch.delenv("CI", raising=False)
    assert run_tests_parallel._default_workers() == 8
    monkeypatch.setenv("CI", "true")
    assert run_tests_parallel._default_workers() == 64
