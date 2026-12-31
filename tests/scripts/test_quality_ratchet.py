"""scripts/quality_ratchet.py as its callers run it: a real git repo, the pinned ruff, a child process."""

from __future__ import annotations

import ast
import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from scripts.code_health import gitio
from scripts.code_health.py_rules import CHECKERS, Ctx
from tests.scripts.test_code_health import _LEGACY, _SWALLOW, _commit, _git

REPO = Path(__file__).resolve().parents[2]
_SWALLOW_2 = _SWALLOW.replace("other", "fresh").replace("pass\n", "return 2\n", 1)
_COPY = "def shared(x):\n" + "".join(f"    x += {i}\n" for i in range(15)) + "    return x\n"


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    skip = shutil.ignore_patterns("__pycache__")
    shutil.copytree(REPO / "scripts/code_health", root / "scripts/code_health", ignore=skip)
    shutil.copytree(REPO / "hermes_agent/compat", root / "hermes_agent/compat", ignore=skip)
    (root / "scripts/ci").mkdir()
    for rel in ("scripts/quality_ratchet.py", "scripts/ci/profile_scope_patterns.json", "pyproject.toml",
                "hermes_agent/__init__.py"):
        shutil.copy2(REPO / rel, root / rel)
    _git(root, "init", "-q", "-b", "main")
    _git(root, "config", "user.email", "t@example.com")
    _git(root, "config", "user.name", "t")
    _commit(root, {".gitignore": "__pycache__/\n", "hermes_agent/compat/moves.py": "MOVES: dict[str, str] = {}\n",
                   "pkg/a.py": _LEGACY + "\n\n" + _SWALLOW})
    return root


def _run(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "scripts/quality_ratchet.py", *args], cwd=repo, capture_output=True,
                          text=True, encoding="utf-8", stdin=subprocess.DEVNULL, timeout=300, check=False)


def _report(repo: Path, *args: str) -> tuple[int, list[dict]]:
    proc = _run(repo, "--json", *args)
    data = json.loads(proc.stdout)  # nothing but the object on stdout
    assert set(data) == {"files", "findings"} and data["files"] > 0, proc.stderr
    for f in data["findings"]:
        assert not Path(f["file"]).is_absolute() and (repo / f["file"]).is_file()
        assert isinstance(f["line"], int) and f["severity"] in ("error", "warning")
        assert f["remediation"] in ("mechanical", "review")
    return proc.returncode, data["findings"]


def _pkg_rules(findings: list[dict]) -> set[tuple[str, str]]:
    return {(f["file"], f["rule"]) for f in findings if f["file"].startswith(("pkg/", "tests/"))}


def test_full_scan_reports_debt_and_passes_while_a_diff_reports_only_what_it_adds(repo):
    base = _git(repo, "rev-parse", "HEAD")
    code, standing = _report(repo)
    assert code == 0
    assert _pkg_rules(standing) == {("pkg/a.py", rule) for rule in ("CC", "BLE001", "S110")}
    assert _report(repo, "--base", base) == (0, [])

    # Fixing one swallowed error pays for no other, in the same file or a new one.
    (repo / "pkg/a.py").write_text(_LEGACY + "\n\n" + _SWALLOW_2, encoding="utf-8")
    code, added = _report(repo, "--base", base)
    assert code == 1 and {(f["scope"], f["rule"]) for f in added} == {("fresh", "BLE001"), ("fresh", "S110")}
    assert _git(repo, "status", "--porcelain") == "M pkg/a.py"  # the scan left nothing behind


def test_an_identity_ignores_lines_above_it_and_tells_repeats_apart(repo):
    def prints() -> set[str]:
        found = [f for f in _report(repo)[1] if f["file"] == "pkg/a.py"]
        assert len({f["fingerprint"] for f in found}) == len(found)
        return {f["fingerprint"] for f in found}

    twice = _SWALLOW + _SWALLOW.partition("\n")[2]
    (repo / "pkg/a.py").write_text(twice, encoding="utf-8")
    before = prints()
    (repo / "pkg/a.py").write_text("X = 1\n\n\n" + twice, encoding="utf-8")
    assert prints() == before


@pytest.mark.parametrize("args, sabotage", [
    (["--base", "no-such-revision"], None),
    (["--base", ""], None),
    ([], "pyproject.toml"),  # no ruff pin: the tool cannot be resolved
    (["--base", "HEAD"], "scripts/ci/profile_scope_patterns.json"),
])
def test_a_scan_that_could_not_run_exits_2_with_no_report(repo, args, sabotage):
    if sabotage:
        (repo / sabotage).write_text("", encoding="utf-8")
    (repo / "pkg/b.py").write_text("B = 1\n", encoding="utf-8")
    proc = _run(repo, "--json", *args)
    assert (proc.returncode, proc.stdout) == (2, ""), proc.stderr
    assert proc.stderr


def test_a_branch_behind_its_base_is_judged_on_its_own_changes(repo):
    _git(repo, "checkout", "-q", "-b", "topic")
    _commit(repo, {"pkg/b.py": "B = 1\n"})
    _git(repo, "checkout", "-q", "main")
    _commit(repo, {"pkg/a.py": _LEGACY})  # main fixed the swallowed error the branch still has
    _git(repo, "checkout", "-q", "topic")
    assert _report(repo, "--base", "main") == (0, [])


def test_the_maintainers_switch_on_the_base_makes_a_diff_advisory(repo):
    config = repo / "scripts/code_health/config.py"
    relaxed = config.read_text(encoding="utf-8").replace('ENFORCEMENT = "blocking"', 'ENFORCEMENT = "advisory"')
    (repo / "pkg/b.py").write_text(_SWALLOW, encoding="utf-8")
    blocking = _git(repo, "rev-parse", "HEAD")
    advisory = _commit(repo, {"scripts/code_health/config.py": relaxed})  # commits pkg/b.py too
    assert _report(repo, "--base", blocking)[0] == 1  # the change under test cannot relax its own check
    (repo / "pkg/c.py").write_text(_SWALLOW, encoding="utf-8")
    code, added = _report(repo, "--base", advisory)
    assert code == 0 and {(f["file"], f["severity"]) for f in added} == {("pkg/c.py", "warning")}


def test_generated_files_are_not_judged(repo):
    block = gitio.GENERATED_BLOCK[0] + "/pkg/a.py linguist-generated\n" + gitio.GENERATED_BLOCK[1]
    _commit(repo, {".gitattributes": block, "pkg/b.py": _SWALLOW})
    assert {f["file"] for f in _report(repo)[1] if f["file"].startswith("pkg/")} == {"pkg/b.py"}


def test_an_unparseable_file_is_a_new_error(repo):
    (repo / "pkg/b.py").write_text("def broken(:\n", encoding="utf-8")
    code, added = _report(repo, "--base", "HEAD")
    assert code == 1 and _pkg_rules(added) == {("pkg/b.py", "MEASURE")}


@pytest.mark.parametrize("path, source, rule, blocks", [
    ("pkg/b.py", "import os\n", "F401", False),
    ("pkg/b.py", 'D = {"k": 1, "k": 2}\n', "F601", True),
    ("pkg/b.py", "import yaml  # type: ignore\n\nyaml.dump(1)\n", "PGH003", True),
    ("pkg/b.py", "import yaml  # noqa\n\nyaml.dump(1)\n", "PGH004", True),
    ("pkg/b.py", "for x in (1, 2):\n    try:\n        print(x)\n    except Exception:\n        continue\n", "S112", False),
    ("pkg/b.py", "try:\n    print(1)\nexcept OSError:\n    raise ValueError('x')\n", "B904", False),
    ("pkg/b.py", "def f():\n    return 1\n    print(2)\n", "HX025", True),
    ("tests/test_b.py", "import pytest\n\n\ndef test_b():\n    with pytest.raises(Exception):\n        f()\n", "B017", True),
    ("tests/test_b.py", "def test_b():\n    assert False\n", "PT015", True),
])
def test_a_planted_case_fails_the_diff_only_when_its_rule_blocks(repo, path, source, rule, blocks):
    (repo / path).parent.mkdir(exist_ok=True)
    (repo / path).write_text(source, encoding="utf-8")
    code, added = _report(repo, "--base", "HEAD")
    assert [f["severity"] for f in added if f["rule"] == rule] == ["error" if blocks else "warning"]
    # A deliberate swallow plants BLE001 too, which blocks by itself.
    assert code == int(blocks or any(f["rule"] == "BLE001" for f in added))


def test_only_a_waiver_that_waives_nothing_is_mechanical(repo):
    waive = "# health: allow {} -- why"
    live = _SWALLOW.replace("Exception:", "Exception:  " + waive.format("BLE001, S110"))
    stale = "def f():\n    return 1  " + waive.format("BLE001") + "\n"
    _commit(repo, {
        "pkg/a.py": live,
        "pkg/stale.py": stale,
        "pkg/in_a_string.py": f'S = "{waive.format("BLE001")}"\n',
        "pkg/misplaced.py": _SWALLOW + "\n\n" + stale,  # the rule does hit this file
        "pkg/out_of_scope.py": f"import os  {waive.format('PLC0415')}\n\nos.getcwd()\n",
        "pkg/base_dependent.py": f"X = 1  {waive.format('HX002')}\n",
        "pkg/several.py": f"X = 1  {waive.format('BLE001, S110')}\n",
    })
    _, standing = _report(repo)
    assert [(f["file"], f["rule"]) for f in standing if f["remediation"] == "mechanical"] == [("pkg/stale.py", "HX026")]
    assert not [f for f in standing if f["file"] == "pkg/a.py"]

    # Swapping one stale waiver for another, comment-only lines included, is a new finding.
    lone = "X = 1\n{}\nY = 2\n"
    base = _commit(repo, {"pkg/stale.py": lone.format(waive.format("BLE001"))})
    (repo / "pkg/stale.py").write_text(lone.format(waive.format("S110")), encoding="utf-8")
    assert Counter(f["rule"] for f in _report(repo, "--base", base)[1]) == {"HX026": 1}


def test_copies_are_reported_from_product_code_only(repo):
    _commit(repo, {"pkg/one.py": _COPY, "pkg/two.py": _COPY.replace("shared", "renamed"),
                   "tests/three.py": _COPY, "pkg/own.py": _COPY.replace("+= 3", "+= 4")})
    copies = {f["file"]: f["message"] for f in _report(repo)[1] if f["rule"] == "DUPLICATE_FUNCTION"}
    assert copies == {"pkg/one.py": "same body as pkg/two.py::renamed", "pkg/two.py": "same body as pkg/one.py::shared"}


@pytest.mark.parametrize("body, line", [
    ("while x:\n    break\n    x()\n", 3),
    ("try:\n    x()\nexcept E:\n    raise\n    x()\n", 5),
    ("match x:\n    case 1:\n        raise E\n        x()\n", 4),
    ("if x:\n    raise E\nx()\n", None),
    ("def f():\n    raise E\n    yield\n", None),  # the empty-generator idiom
    ("f = lambda: 1 if x else 2\n", None),
])
def test_unreachable_statement(body, line):
    assert list(CHECKERS["HX025"](ast.parse(body), Ctx())) == ([line] if line else [])
