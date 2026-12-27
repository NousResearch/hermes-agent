"""scripts/check_bootstrap_entries.py: a ``-m`` child that needs a dependency before it can activate one is flagged."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import check_bootstrap_entries as guard

REPO = Path(__file__).resolve().parents[2]
_SPAWN = 'import sys\nARGV = [sys.executable, "-P", "-m", "agent.child"]\n'
_GOOD = '''"""Doc."""
from __future__ import annotations
import json
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    import yaml
try:
    import hermes_bootstrap
except ModuleNotFoundError as exc:
    if exc.name != "hermes_bootstrap":
        raise
import yaml
'''


@pytest.fixture
def judge(tmp_path, monkeypatch):
    """Problems of a repo holding the given files, judged with empty exception lists."""
    for name in ("STDLIB_ONLY_ENTRIES", "CALLER_SUPPLIES_DEPS_ENTRIES", "BASELINE_DEFERRED_ENTRIES",
                 "LATE_BOOTSTRAP_FILES"):
        monkeypatch.setattr(guard, name, frozenset())

    def run(files):
        for rel, text in files.items():
            (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / rel).write_text(text, encoding="utf-8")
        return guard.problems(tmp_path, tracked=list(files))
    return run


@pytest.mark.parametrize("child", [
    _GOOD,
    "import os\nimport hermes_bootstrap\nimport yaml\n",
    'if __name__ == "__main__":\n    import hermes_bootstrap\nimport yaml\n',
])
def test_bootstrap_first_children_pass(judge, child):
    assert judge({"agent/child.py": child, "agent/parent.py": _SPAWN}) == []


@pytest.mark.parametrize("child, reason", [
    ("from hermes_cli.manifest import M\nimport hermes_bootstrap\n", "agent/child.py:1: `hermes_cli` is imported before"),
    ("try:\n    import yaml\nexcept ImportError:\n    yaml = None\nimport hermes_bootstrap\n", "`yaml` is imported before"),
    ("from . import wire\nimport hermes_bootstrap\n", "a relative import is imported before"),
    ("import os\ndef main():\n    import hermes_bootstrap\n", "not imported at module top"),
    ("import os\nif os.name == 'nt':\n    import hermes_bootstrap\n", "not imported at module top"),
    ('if __name__ != "__main__":\n    import hermes_bootstrap\nimport yaml\n', "`yaml` is imported before"),
])
def test_late_bootstrap_is_flagged_without_a_spawn_site(judge, child, reason):
    [problem] = judge({"agent/child.py": child})
    assert reason in problem


def test_a_from_import_of_the_bootstrap_is_checked_without_a_spawn_site(judge):
    [problem] = judge({"agent/child.py": "import ruamel.yaml\nfrom hermes_bootstrap import foo\n"})
    assert "agent/child.py:1: `ruamel` is imported before" in problem
    assert judge({"agent/child.py": "from hermes_bootstrap import foo\nimport ruamel.yaml\n"}) == []


@pytest.mark.parametrize("spawn", [
    _SPAWN, 'MODULE = "agent.child"\ndef argv(py):\n    return (py, "-m", MODULE)\n', 'run("python", "-m", "agent.child")\n'])
def test_an_unlisted_spawned_module_is_flagged(judge, spawn):
    [problem] = judge({"agent/child.py": "import json\n", "agent/parent.py": spawn})
    assert "agent/child.py" in problem and "agent/parent.py" in problem
    [missing] = judge({"agent/parent.py": spawn})
    assert "not a tracked module" in missing


def test_a_listed_module_passes_until_its_entry_is_stale(judge, monkeypatch):
    monkeypatch.setattr(guard, "STDLIB_ONLY_ENTRIES", frozenset({"agent.child"}))
    assert judge({"agent/child.py": "import json\n", "agent/parent.py": _SPAWN}) == []
    for files, reason in (({"agent/parent.py": _SPAWN}, "no such module"),
                          ({"agent/child.py": "import json\n"}, "nothing starts it"),
                          ({"agent/child.py": _GOOD, "agent/parent.py": _SPAWN}, "bootstrap-first now")):
        [problem] = judge(files)
        assert "stale entry agent.child" in problem and reason in problem


def test_runs_without_dependencies_and_fails_on_a_bad_file(tmp_path):
    """CI runs the guard on an interpreter that has no packages."""
    (tmp_path / "scripts").mkdir()
    shutil.copy(REPO / "scripts/check_bootstrap_entries.py", tmp_path / "scripts")
    (tmp_path / "agent").mkdir()
    (tmp_path / "agent/child.py").write_text("import yaml\nimport hermes_bootstrap\n", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")} | {"PYTHONPATH": str(REPO)}
    for command in (["init", "-q"], ["add", "-A"]):
        subprocess.run(["git", *command], cwd=tmp_path, env=env, check=True, timeout=60)

    done = subprocess.run([sys.executable, "-S", "scripts/check_bootstrap_entries.py"], cwd=tmp_path, env=env,
                          capture_output=True, text=True, encoding="utf-8", timeout=120, check=False)

    assert done.returncode == 1 and "agent/child.py:1: `yaml` is imported before" in done.stderr, done
