"""scripts/check_dead_code.py and scripts/check_dependency_usage.py judge only the shipped tree: the
pyproject packages and the root modules. Tests, scripts and other trees feed vulture's name usage but
are never reported, and deptry never scans them."""

import importlib.util
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _tree(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "pyproject.toml").write_text(
        '[tool.setuptools.packages.find]\ninclude = ["agent", "agent.*", "plugins", "plugins.*"]\n',
        encoding="utf-8")
    for d in ("agent", "plugins", "tests", "skills", "scripts"):
        (root / d).mkdir()
    for f in ("cli.py", "setup.py", "README.md"):
        (root / f).write_text("", encoding="utf-8")
    return root


def test_dead_code_reports_shipped_findings_only(tmp_path):
    dead = _load("check_dead_code")
    shipped = dead.shipped_roots(_tree(tmp_path))
    assert shipped == ["agent", "plugins", "cli.py"]
    reported = [
        "agent/x.py:3: unused function 'f' (60% confidence)",
        "cli.py:9: unused import 'os' (90% confidence)",
        "plugins\\web\\p.py:1: unused variable 'v' (60% confidence)",
    ]
    dropped = [
        "tests/agent/test_x.py:3: unused function 'helper' (60% confidence)",
        "scripts/tool.py:1: unused import 'sys' (90% confidence)",
        "agentic/x.py:1: unused function 'g' (60% confidence)",
        "tui_gateway/contracts/events.py:5: unused variable 'field' (60% confidence)",
    ]
    assert [line for line in reported + dropped if dead.is_reported(line, shipped + ["tui_gateway"])] == reported


def test_dependency_usage_excludes_everything_outside_the_shipped_tree(tmp_path):
    deps = _load("check_dependency_usage")
    assert deps.excluded_entries(_tree(tmp_path)) == ["scripts/", "setup.py", "skills/", "tests/"]
