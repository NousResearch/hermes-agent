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
    "plugins/demo/__init__.py": "",
    "tests/__init__.py": "",
    "tests/test_eager.py": "import pkg.eager\n",
    "tests/test_lazy.py": "from pkg.lazy import use\n",
    "tests/test_twice_lazy.py": "from pkg.twice_lazy import use\n",
    "tests/test_patch_string.py": "from unittest import mock\nP = mock.patch('pkg.leaf.VALUE', 2)\n",
    "tests/test_other.py": "import pkg.other\n",
    "tests/test_reader.py": "import pkg.reader\n",
    "tests/test_any_name.py": "import importlib\ndef test_x(name):\n    importlib.import_module(name)\n",
    "tests/test_in_pkg.py": "import importlib\ndef test_x(n):\n    importlib.import_module(f'pkg.{n}')\n",
    "tests/sub/__init__.py": "",
    "tests/sub/conftest.py": "import pkg.other\n",
    "tests/sub/test_under_conftest.py": "def test_x():\n    pass\n",
    "tests/sub/test_conftest.py": "import pkg.leaf\n",
    "loose.cfg": "x = 1\n",
}


def _repo(tmp_path: Path) -> Path:
    for rel, text in _TREE.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(textwrap.dedent(text), encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "-A"], cwd=tmp_path, check=True)
    return tmp_path


def test_selection_is_complete_for_every_edge_kind_and_nothing_else(tmp_path):
    root = _repo(tmp_path)

    def picked(*changed: str) -> tuple[str | None, set[str]]:
        reason, tests, total = test_impact.select(list(changed), root=root)
        assert total == 10
        return reason, set(tests)

    # A test loading a computed module name could load anything, so it runs for every change.
    always = {"tests/test_any_name.py"}
    # Module-level import, one lazy hop, a mock.patch string and a computed name inside the package
    # all reach the change; an unrelated test, one past two lazy hops, and a test under a conftest
    # that does not reach it are not selected. test_conftest.py is a test, not a conftest.
    assert picked("pkg/leaf.py") == (None, always | {
        "tests/test_eager.py", "tests/test_lazy.py", "tests/test_patch_string.py", "tests/test_in_pkg.py",
        "tests/sub/test_conftest.py",
    })
    # A conftest's imports run for every test under it, so reaching the conftest selects its subtree.
    assert picked("pkg/other.py") == (None, always | {
        "tests/test_other.py", "tests/test_in_pkg.py", "tests/sub/test_under_conftest.py", "tests/sub/test_conftest.py",
    })
    # A package __init__ runs before every module in it.
    assert picked("pkg/__init__.py")[1] >= {"tests/test_eager.py", "tests/test_lazy.py", "tests/test_other.py"}
    # A conftest selects every test under it; a changed test selects itself.
    assert picked("tests/sub/conftest.py") == (None, always | {"tests/sub/test_under_conftest.py",
                                                                "tests/sub/test_conftest.py"})
    assert picked("tests/test_other.py") == (None, always | {"tests/test_other.py"})
    # A data file maps to the code that names it; one nothing names runs everything.
    assert picked("pkg/data/table.json") == (None, always | {"tests/test_reader.py", "tests/test_in_pkg.py"})
    assert picked("loose.cfg")[0] == "no Python file names loose.cfg"
    # Untraceable changes run everything: a deleted or renamed module (its importers can no longer be
    # resolved), a plugin (loaded by path), the harness and dependency manifests. Prose runs nothing.
    assert picked("pkg/gone.py")[0] == "pkg/gone.py was deleted or renamed"
    assert picked("plugins/demo/__init__.py")[0] is not None
    assert picked("tests/conftest.py")[0] is not None
    assert picked("pyproject.toml")[0] is not None
    assert picked("docs/notes.md") == (None, set())


def test_local_runs_cap_workers_and_ci_uses_every_cpu(monkeypatch):
    monkeypatch.setattr(run_tests_parallel.os, "cpu_count", lambda: 64)
    monkeypatch.delenv("CI", raising=False)
    assert run_tests_parallel._default_workers() == 8
    monkeypatch.setenv("CI", "true")
    assert run_tests_parallel._default_workers() == 64
