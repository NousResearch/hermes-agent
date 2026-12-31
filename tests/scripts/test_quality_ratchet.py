"""scripts/quality_ratchet.py as its callers run it: a real git repo, the pinned ruff, a child process."""

from __future__ import annotations

import ast
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from scripts.code_health import gitio
from scripts.code_health.py_rules import CHECKERS, Ctx
from scripts.code_health.report import without_waiver
from scripts.code_health.ruff_runner import pinned_version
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
    # The scan left nothing behind, ignored files included.
    assert _git(repo, "status", "--porcelain", "--ignored") == "M pkg/a.py"


_BRANCHES = "def f(a, b, g):\n    if a:\n        {}\n    if b:\n        {}\n"


@pytest.mark.parametrize("rule, bad, good", [
    ("PGH003", "g()  # type: ignore", "g()"),
    ("HX025", "return\n        g()", "g()"),
    ("BLE001", "try:\n            g()\n        except Exception:\n            return",
     "try:\n            g()\n        except Exception:\n            raise"),
])
@pytest.mark.parametrize("elsewhere", ["", "def also():\n    return 1\n\n\n"])
def test_moving_a_violation_to_an_identical_line_is_new(repo, rule, bad, good, elsewhere):
    base = _commit(repo, {"pkg/b.py": _BRANCHES.format(bad, good)})
    (repo / "pkg/b.py").write_text(elsewhere + _BRANCHES.format(good, bad), encoding="utf-8")
    code, added = _report(repo, "--base", base)
    assert code == 1 and [f["rule"] for f in added] == [rule]


def test_old_debt_stays_old_when_its_block_is_wrapped_unwrapped_or_edited(repo):
    clean = "    try:\n        g()\n    except Exception:\n        raise\n"  # the twin that makes the line ambiguous
    debt = "    if a:\n        try:\n            g()\n        except Exception:\n            return\n"
    base = _commit(repo, {"pkg/b.py": "def f(a, g):\n" + clean + debt})
    wrapped = "    with a:\n" + "".join("    " + line for line in debt.splitlines(keepends=True))
    unwrapped = "".join(line[4:] for line in debt.splitlines(keepends=True)[1:])
    for body in (wrapped, unwrapped, debt.replace("if a:", "if a is None:")):
        (repo / "pkg/b.py").write_text("def f(a, g):\n" + clean + body, encoding="utf-8")
        assert _report(repo, "--base", base) == (0, []), body


def test_a_handler_unindented_out_of_a_block_that_stays_is_still_old(repo):
    debt = "    try:\n        g()\n    except Exception:\n        return None\n"
    clean = debt.replace("return None", "raise")
    inside = "".join("    " + line for line in debt.splitlines(keepends=True))
    stays = "".join("    " + line for line in clean.splitlines(keepends=True))
    for first in ("        setup()\n", stays):  # the block may keep a clean twin of its own
        head = "from x import setup\n\n\ndef f(a, g):\n    if a:\n" + first
        base = _commit(repo, {"pkg/b.py": head + inside + clean})
        (repo / "pkg/b.py").write_text(head + debt + clean, encoding="utf-8")
        assert _report(repo, "--base", base) == (0, []), first


def test_a_directive_on_its_own_line_stays_old_when_the_comments_around_it_change(repo):
    base = _commit(repo, {"pkg/b.py": "# ruff: noqa\n\nx = 1\n"})
    for after in ("# ruff: noqa\n# keep notes here\n\nx = 1\n", "# notes\n\n# ruff: noqa\nx = 1\n",
                  "# notes\n# ruff: noqa\n\nx = 2\n"):
        (repo / "pkg/b.py").write_text(after, encoding="utf-8")
        assert _report(repo, "--base", base) == (0, []), after
    (repo / "pkg/b.py").write_text("# ruff: noqa\n\nx = 1\n# flake8: noqa\n", encoding="utf-8")
    assert [(f["rule"], f["line"]) for f in _report(repo, "--base", base)[1]] == [("PGH004", 4)]


def test_a_moved_function_keeps_its_blanket_ignore_but_not_a_new_one(repo):
    held = "@(  # type: ignore\n    lambda f: f\n)\ndef held(g):\n    g()  # type: ignore\n    g()\n"
    other = "def other():\n" + "".join(f"    x{i} = {i}\n" for i in range(9))
    base = _commit(repo, {"pkg/b.py": held + "\n\n" + other, "pkg/c.py": "C = 1\n"})
    for b, c in ((other + "\n\n" + held, "C = 1\n"), (other, "C = 1\n\n\n" + held)):
        (repo / "pkg/b.py").write_text(b, encoding="utf-8")
        (repo / "pkg/c.py").write_text(c, encoding="utf-8")
        assert _report(repo, "--base", base) == (0, [])
    signature = "def old(x, y='old'):  # type: ignore\n    return old(x, y)\n"
    renamed = _commit(repo, {"pkg/b.py": other, "pkg/c.py": "C = 1\n\n\n" + signature})
    (repo / "pkg/c.py").write_text("C = 1\n\n\n" + signature.replace("old(x", "new(x"), encoding="utf-8")
    assert _report(repo, "--base", renamed) == (0, [])
    (repo / "pkg/b.py").write_text(other, encoding="utf-8")
    (repo / "pkg/c.py").write_text("C = 1\n\n\n" + held + "    g()  # type: ignore\n", encoding="utf-8")
    assert [f["rule"] for f in _report(repo, "--base", base)[1]] == ["PGH003"]


def test_deleting_a_violation_never_pays_for_one_added_to_a_line_another_file_already_had(repo):
    base = _commit(repo, {"pkg/b.py": "x = 1  # type: ignore\nB = 2\n", "pkg/c.py": "x = 1\nC = 3\n"})
    (repo / "pkg/b.py").write_text("B = 2\n", encoding="utf-8")
    (repo / "pkg/c.py").write_text("x = 1  # type: ignore\nC = 3\n", encoding="utf-8")
    assert [(f["file"], f["rule"]) for f in _report(repo, "--base", base)[1]] == [("pkg/c.py", "PGH003")]
    (repo / "pkg/c.py").write_text("x = 1\nC = 3\n", encoding="utf-8")
    (repo / "pkg/d.py").write_text("x = 1  # type: ignore\n", encoding="utf-8")  # a real move
    assert _report(repo, "--base", base) == (0, [])


def test_a_guard_moved_onto_the_place_of_another_guard_is_still_a_move(repo):
    guard = "try:\n    import {}\nexcept Exception:\n    {}\n"
    moved = guard.format("json", "pass")
    base = _commit(repo, {"pkg/b.py": moved + "B = 1\n", "pkg/c.py": guard.format("yaml", "raise") + "C = 1\n"})
    (repo / "pkg/b.py").write_text("B = 1\n", encoding="utf-8")
    (repo / "pkg/c.py").write_text(moved + "C = 1\n", encoding="utf-8")
    assert [f for f in _report(repo, "--base", base)[1] if f["severity"] == "error"] == []


def test_old_dead_code_does_not_hide_new_dead_code(repo):
    base = _commit(repo, {"pkg/b.py": "def f(log):\n    log()\n    return\n    log()\n"})
    (repo / "pkg/b.py").write_text("def f(log):\n    return\n    log()\n    log()\n", encoding="utf-8")
    assert [f["rule"] for f in _report(repo, "--base", base)[1]] == ["HX025"]
    base = _commit(repo, {"pkg/b.py": "def f(a, log):\n    return\n    if a:\n        log(1)\n"})
    (repo / "pkg/b.py").write_text("def f(a, log):\n    return\n    if a:\n        log(1)\n        log(2)\n", encoding="utf-8")
    assert [(f["rule"], f["line"]) for f in _report(repo, "--base", base)[1]] == [("HX025", 5)]


def test_deleting_a_clean_twin_leaves_the_other_ones_debt_old(repo):
    block = "    try:\n        g()\n    except Exception:\n        {}\n"
    clean, debt = block.format("raise"), block.format("pass")
    for before, after in ((clean + debt, debt), (debt + clean, debt), (clean + clean + debt, clean + debt)):
        base = _commit(repo, {"pkg/b.py": "def f(g):\n" + before})
        (repo / "pkg/b.py").write_text("def f(g):\n" + after, encoding="utf-8")
        assert _report(repo, "--base", base) == (0, []), (before, after)
    # Identical lines side by side: one fixed, the next broken, none deleted.
    base = _commit(repo, {"pkg/b.py": "def f(g):\n    g()  # type: ignore\n    g()\n"})
    (repo / "pkg/b.py").write_text("def f(g):\n    g()\n    g()  # type: ignore\n", encoding="utf-8")
    assert [(f["rule"], f["line"]) for f in _report(repo, "--base", base)[1]] == [("PGH003", 3)]


@pytest.mark.platforms("posix")
def test_a_symlink_and_its_target_are_judged_alike(repo):
    _commit(repo, {"pkg/b.py": _SWALLOW.replace("Exception:", "Exception:  # health: allow BLE001, S110 -- why")
                   + "\n\n" + _SWALLOW_2.replace("Exception:", "Exception:  # health: allow BLE001 -- why")})
    (repo / "pkg/link.py").symlink_to("b.py")
    _git(repo, "add", "pkg/link.py")
    found = _pkg_rules(_report(repo)[1])
    assert {rule for path, rule in found if path == "pkg/link.py"} == {rule for path, rule in found if path == "pkg/b.py"}
    assert ("pkg/link.py", "HX026") not in found


def test_a_module_renamed_to_typescript_needs_no_typescript_toolchain(repo):
    _git(repo, "mv", "pkg/a.py", "pkg/a.ts")
    assert _report(repo, "--base", "HEAD") == (0, [])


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


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("tool, script", [
    ("git", 'case "$1" in merge-base) exit 128;; esac\nexec {real} "$@"\n'),
    ("ruff", 'case "$1" in --version) echo "ruff {pin}";; esac\n'),  # exits 0 and reports nothing
    ("ruff", 'case "$1" in --version) echo "ruff {pin}";; *) echo "{{}}";; esac\n'),
    ("ruff", 'case "$1" in --version) echo "ruff {pin}";; *) echo "[{{\\"filename\\": \\"/x.py\\", '
             '\\"location\\": {{\\"row\\": 1}}, \\"code\\": \\"F401\\"}}]";; esac\n'),
])
def test_a_tool_that_fails_quietly_is_not_a_clean_scan(repo, tmp_path, monkeypatch, tool, script):
    (tmp_path / "bin").mkdir()
    stub = tmp_path / "bin" / tool
    stub.write_text("#!/bin/sh\n" + script.format(real=shutil.which("git"), pin=pinned_version(REPO)), encoding="utf-8")
    stub.chmod(0o755)
    monkeypatch.setenv("PATH", str(stub.parent), prepend=os.pathsep)
    (repo / "pkg/b.py").write_text("B = 1\n", encoding="utf-8")
    proc = _run(repo, "--json", "--base", "HEAD")
    assert (proc.returncode, proc.stdout) == (2, ""), proc.stderr


@pytest.mark.parametrize("path", ["scripts/code_health/config.py", "pkg/a.py"])  # read by itself, or only by git grep
def test_a_base_file_git_cannot_read_is_not_an_absent_one(repo, path):
    (repo / "pkg/b.py").write_text("B = 1\n", encoding="utf-8")
    blob = _git(repo, "rev-parse", f"HEAD:{path}")
    stored = repo / ".git/objects" / blob[:2] / blob[2:]
    stored.chmod(0o644)
    stored.unlink()
    proc = _run(repo, "--json", "--base", "HEAD")
    assert (proc.returncode, proc.stdout) == (2, ""), proc.stderr


def test_a_broken_engine_exits_2(repo):
    (repo / "scripts/code_health/quality.py").unlink()
    assert _run(repo, "--json").returncode == 2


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
    off = _commit(repo, {"scripts/code_health/config.py": relaxed.replace('ENFORCEMENT = "advisory"', 'ENFORCEMENT = "off"')})
    (repo / "pkg/d.py").write_text(_SWALLOW, encoding="utf-8")
    assert _report(repo, "--base", off) == (0, [])


def test_a_file_in_a_declared_encoding_is_measured(repo):
    path = repo / "pkg/latin.py"
    path.write_bytes("# coding: latin-1\nX = 'caf\xe9'\n".encode("latin-1"))
    base = _commit(repo, {"pkg/b.py": "B = 1\n"})
    path.write_bytes(path.read_bytes() + b"# a note\nK = {'\xe9': 1, '\xe8': 2}\n")  # two keys, not one
    assert _report(repo, "--base", base) == (0, [])
    path.write_bytes(path.read_bytes() + b"D = {1: 1, 1: 2}\n")
    assert [(f["rule"], f["line"]) for f in _report(repo, "--base", base)[1]] == [("F601", 5)]
    # These bytes are UTF-8 for one of the keys, but the declaration decides: Python sees two.
    path.write_bytes(b"# coding: latin-1\nD = {'\xc3\xa9': 1, '\\u00e9': 2}\n")
    assert _report(repo, "--base", base) == (0, [])
    # A replacement character in the source is a character like any other.
    path.write_bytes("# coding: utf8\nX = '\ufffd'\n".encode())
    assert _report(repo, "--base", base) == (0, [])
    # Declared, but not what the bytes are: Python rejects these, so they are not clean.
    for declared, text in (("utf-8", b"\xe9"), ("ascii", b"\xe9"), ("ascii", b"\xc3\xa9"), ("no-such-codec", b"e"),
                           ("base64_codec", b"e")):
        path.write_bytes(b"# coding: " + declared.encode() + b"\nX = '" + text + b"'\n")
        assert _pkg_rules(_report(repo, "--base", base)[1]) == {("pkg/latin.py", "MEASURE")}, declared


def test_generated_files_are_not_judged(repo):
    block = gitio.GENERATED_BLOCK[0] + "/pkg/a.py linguist-generated\n" + gitio.GENERATED_BLOCK[1]
    _commit(repo, {".gitattributes": block, "pkg/b.py": _SWALLOW, "pkg/gone.py": "G = 1\n"})
    (repo / "pkg/gone.py").unlink()  # tracked, but no longer in the working tree
    counts = {json.loads(_run(repo, "--json", *args).stdout)["files"] for args in ((), ("--base", "HEAD"))}
    assert len(counts) == 1
    assert {f["file"] for f in _report(repo)[1] if f["file"].startswith("pkg/")} == {"pkg/b.py"}


def test_an_unparseable_file_is_a_new_error(repo):
    (repo / "pkg/b.py").write_text("def broken(:\n", encoding="utf-8")
    code, added = _report(repo, "--base", "HEAD")
    assert code == 1 and _pkg_rules(added) == {("pkg/b.py", "MEASURE")}


@pytest.mark.parametrize("path, source, rule, blocks", [
    ("pkg/b.py", "import os\n", "F401", False),
    ("pkg/b.py", 'D = {"k": 1, "k": 2}\n', "F601", True),
    ("pkg/b.py", "import yaml  # type: ignore\n\nyaml.dump(1)\n", "PGH003", True),
    ("pkg/b.py", "# ruff: noqa because it is generated\n", "PGH004", True),
    ("pkg/b.py", "# type: ignore\nX = 1\n", "PGH003", True),
    ("pkg/b.py", "# ty: ignore (generated)\nX = 1\n", "PGH003", True),
    ("pkg/b.py", "X = 1  # ty : ignore\n", "PGH003", True),
    ("pkg/b.py", "import yaml  # noqa\n\nyaml.dump(1)\n", "PGH004", True),
    ("pkg/b.py", "for x in (1, 2):\n    try:\n        print(x)\n    except Exception:\n        continue\n", "S112", False),
    ("pkg/b.py", "try:\n    print(1)\nexcept OSError:\n    raise ValueError('x')\n", "B904", False),
    ("pkg/b.py", "def f():\n    return 1\n    print(2)\n", "HX025", True),
    ("tests/test_b.py", "import pytest\n\n\ndef test_b():\n    with pytest.raises(Exception, check=bool):\n        int('x')\n", "B017", False),
    ("tests/test_b.py", "def test_b():\n    assert False\n", "PT015", False),
])
def test_a_planted_case_fails_the_diff_only_when_its_rule_blocks(repo, path, source, rule, blocks):
    (repo / path).parent.mkdir(exist_ok=True)
    (repo / path).write_text(source, encoding="utf-8")
    code, added = _report(repo, "--base", "HEAD")
    assert [f["severity"] for f in added if f["rule"] == rule] == ["error" if blocks else "warning"]
    # A deliberate swallow plants BLE001 too, which blocks by itself.
    assert code == int(blocks or any(f["rule"] == "BLE001" for f in added))


def test_prose_about_a_suppression_is_not_one(repo):
    prose = ("# pyright: ignore\n"
             "R = 1  # noqa : F401\nQ = 1  # ty: ignore [misc]\nP = 1  # noqa-like\n"  # they name a code, or are a word
             "O = 1  # ruff: noqa\nN = 1  # TYPE: IGNORE\nM = 1  # ty: ignore# why\n"  # no tool honours these
             "# Import it instead of adding # noqa here.\n"
             "# mypy wanted # type: ignore\n"
             "# noqa is validated by the linter\n# type: ignore comments are too\n"
             "U = 1\n# Written like this:\n# type: ignore\n"
             "X = 1  # better than # type: ignore on every use\n"
             "W = 1  # type: ignore[misc] -- instead of # noqa here\n"
             "T = 1  # pyright: ignore[reportX] # Prefer a cast over # pyright: ignore\n"
             "S = 1  # pyright: ignore[reportX] # pyright: ignore # would hide more\n"
             "V = 1  # noqa: E501 -- instead of # type: ignore here\n")
    (repo / "pkg/b.py").write_text(prose, encoding="utf-8")
    assert _report(repo, "--base", "HEAD") == (0, [])
    (repo / "pkg/b.py").write_text(prose + "Y = 1  # noqa # why\nZ = 1  # noqa: E501 # type: ignore\n", encoding="utf-8")
    assert [(f["rule"], f["line"]) for f in _report(repo, "--base", "HEAD")[1]] == [("PGH004", 20), ("PGH003", 21)]


def test_prose_added_to_an_old_suppression_is_not_a_second_one(repo):
    base = _commit(repo, {"pkg/b.py": "X = 1  # type: ignore\n"})
    (repo / "pkg/b.py").write_text("X = 1  # type: ignore # Prefer a cast to # type: ignore\n", encoding="utf-8")
    assert _report(repo, "--base", base) == (0, [])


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
        "pkg/script.py": f"# /// script\n# {waive.format('BLE001')}\n# ///\nX = 1\n",
        "pkg/several.py": f"X = 1  {waive.format('BLE001, S110')}\n",
        **{f"pkg/directive_{i}.py": f"X = 1  # health: allow BLE001 -- {why}\n"
           for i, why in enumerate(("noqa", "type: ignore", "see # noqa", "pragma: no cover", "/// script",
                                     "not `health: allow F821 -- x` here"))},
    })
    _, standing = _report(repo)
    assert [(f["file"], f["rule"]) for f in standing if f["remediation"] == "mechanical"] == [("pkg/stale.py", "HX026")]
    assert not [f for f in standing if f["file"] == "pkg/a.py"]

    # `# pragma no cover` would drop the line from coverage; `# Note: pragma no cover` does not.
    assert without_waiver("# health: allow BLE001 -- pragma no cover") == "# Note: pragma no cover"

    # Applying the replacement removes that finding, adds none, and leaves the program as it was.
    [fix] = [f for f in standing if f["remediation"] == "mechanical"]
    lines = stale.splitlines()
    lines[fix["line"] - 1] = fix["replacement"]
    assert lines == ["def f():", "    return 1  # Note: why"]
    (repo / "pkg/stale.py").write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert _report(repo)[1] == [f for f in standing if f != fix]

    # Never rewritable: a file declaring another encoding, or one ruff cannot read (which is not clean either).
    for name, head, text in (("declared", "# coding: latin-1\n", "cafe"), ("undeclared", "", "caf\xe9")):
        source = f'{head}X = "{text}"  {waive.format("BLE001")}\n'
        (repo / f"pkg/latin_{name}.py").write_bytes(source.encode("latin-1"))
    _git(repo, "add", "pkg")
    assert {(f["file"], f["rule"]) for f in _report(repo)[1] if "latin" in f["file"]} == {
        ("pkg/latin_undeclared.py", "MEASURE")}

    # Python does not end a line at U+2028 or a form feed, so neither may the replacement.
    odd = "Y = 1\x0c\nX = 1  " + waive.format("BLE001") + "\u2028reason\n"
    _commit(repo, {"pkg/stale.py": odd})
    [fix] = [f for f in _report(repo)[1] if f["rule"] == "HX026"]
    assert (fix["line"], fix["replacement"]) == (2, "X = 1  # Note: why\u2028reason")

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


def test_only_constant_dict_keys_can_repeat():
    source = """D = {f"{next(i)}": 1, f"{next(i)}": 2, g(): 3, g(): 4, **a, **a, "k": 5, 1: 6,
     "k": 7, "1": 8,
     True: 9}"""
    assert list(CHECKERS["F601"](ast.parse(source), Ctx())) == [2, 3]


@pytest.mark.parametrize("body, line", [
    ("while x:\n    break\n    x()\n", 3),
    ("try:\n    x()\nexcept E:\n    raise\n    x()\n", 5),
    ("match x:\n    case 1:\n        raise E\n        x()\n", 4),
    ("if x:\n    raise E\nx()\n", None),
    ("def f():\n    raise E\n    yield\n", None),  # a lone yield makes it a generator, whatever it yields
    ("async def f():\n    return\n    yield {}\n", None),
    ("def f():\n    raise E\n    if False:\n        yield\n", None),
    ("def f():\n    raise E\n    if False:\n        x()\n        yield\n", 3),
    ("def f():\n    raise E\n    yield from ()\n", None),
    ("def f():\n    return\n    data = load()\n    yield from data\n", 3),  # real work, cut off
    ("def f():\n    return 1\n    x()\n    def g():\n        yield\n", 3),
    ("f = lambda: 1 if x else 2\n", None),
])
def test_unreachable_statement(body, line):
    assert next(iter(CHECKERS["HX025"](ast.parse(body), Ctx())), None) == line
