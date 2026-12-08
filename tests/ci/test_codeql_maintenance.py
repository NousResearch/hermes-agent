"""The CodeQL maintenance scripts under scripts/ci: canary check, trusted-function pin, drift."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "ci"))

import check_codeql_canaries as canaries
import check_codeql_trusted_functions as pins
import codeql_alert_drift as drift
import codeql_maintenance_issue as issue

CANARY = """\
\"\"\"``EXPECT ALERT`` functions must be flagged; ``EXPECT CLEAN`` functions must not.\"\"\"


def bad(path):
    \"\"\"EXPECT ALERT (py/path-injection): unchecked.\"\"\"
    open(path)


def good(path):
    \"\"\"EXPECT CLEAN: fixed path.\"\"\"
    open("fixed")


def through_helper(path):
    \"\"\"EXPECT ALERT (sink: utils/files.py): reported in the helper.\"\"\"
    helper(path)


def windows_only(path):
    \"\"\"EXPECT ALERT (only: windows).\"\"\"
    open(path)
"""
CANARY_FILE = ".github/codeql/canaries/python/sample.py"


def _result(rule: str, uri: str, line: int, *, flow_from: tuple[str, int] | None = None) -> dict:
    def location(u: str, n: int) -> dict:
        return {"physicalLocation": {"artifactLocation": {"uri": u}, "region": {"startLine": n}}}

    result = {"ruleId": rule, "locations": [location(uri, line)]}
    if flow_from:
        steps = [{"location": location(*flow_from)}, {"location": location(uri, line)}]
        result["codeFlows"] = [{"threadFlows": [{"locations": steps}]}]
    return result


def _sarif(tmp_path: Path, results: list[dict], rules: list[str] | None = None) -> Path:
    rules = rules if rules is not None else sorted({r["ruleId"] for r in results})
    document = {"runs": [{"tool": {"driver": {"rules": [{"id": rule} for rule in rules]}}, "results": results}]}
    path = tmp_path / "out" / "python.sarif"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


@pytest.fixture
def canary_root(tmp_path: Path) -> Path:
    target = tmp_path / CANARY_FILE
    target.parent.mkdir(parents=True)
    target.write_text(CANARY, encoding="utf-8")
    return tmp_path


GOOD_RESULTS = [
    _result("py/path-injection", CANARY_FILE, 6),
    _result("py/path-injection", "utils/files.py", 40, flow_from=(CANARY_FILE, 16)),
]


def _run_canaries(root: Path, tmp_path: Path, results: list[dict], variant: str = "") -> int:
    return canaries.main(["--root", str(root), "--language", "python", f"--variant={variant}",
                          str(_sarif(tmp_path, results))])


def test_canary_markers_skip_prose_and_parse_options(canary_root: Path) -> None:
    cases = canaries.load_cases(canary_root, "python")
    assert [(c.line, c.expect_alert, c.query, c.sink, c.only) for c in cases] == [
        (5, True, "py/path-injection", None, None),
        (10, False, None, None, None),
        (15, True, None, "utils/files.py", None),
        (20, True, None, None, "windows"),
    ]


def test_canaries_pass_when_every_case_is_as_expected(canary_root: Path, tmp_path: Path) -> None:
    assert _run_canaries(canary_root, tmp_path, GOOD_RESULTS) == 0


def test_canaries_fail_on_a_missed_alert(canary_root: Path, tmp_path: Path, capsys) -> None:
    assert _run_canaries(canary_root, tmp_path, GOOD_RESULTS[1:]) == 1
    assert "sample.py:5: expected py/path-injection, not reported" in capsys.readouterr().out


def test_canaries_fail_when_another_query_reports_the_expected_line(canary_root: Path, tmp_path: Path) -> None:
    results = [_result("py/other", CANARY_FILE, 6), GOOD_RESULTS[1]]
    assert _run_canaries(canary_root, tmp_path, results) == 1


def test_canaries_fail_on_an_alert_in_a_clean_case(canary_root: Path, tmp_path: Path, capsys) -> None:
    assert _run_canaries(canary_root, tmp_path, [*GOOD_RESULTS, _result("py/x", CANARY_FILE, 11)]) == 1
    assert "sample.py:10: expected clean, reported by py/x" in capsys.readouterr().out


def test_canaries_fail_when_the_helper_result_does_not_start_in_the_case(canary_root: Path, tmp_path: Path) -> None:
    elsewhere = _result("py/path-injection", "utils/files.py", 40, flow_from=("app/routes.py", 3))
    assert _run_canaries(canary_root, tmp_path, [GOOD_RESULTS[0], elsewhere]) == 1


def test_variant_only_cases_are_expected_in_that_variant_and_clean_elsewhere(canary_root: Path, tmp_path: Path) -> None:
    windows_hit = _result("py/path-injection", CANARY_FILE, 21)
    assert _run_canaries(canary_root, tmp_path, GOOD_RESULTS, variant="-windows") == 1
    assert _run_canaries(canary_root, tmp_path, [*GOOD_RESULTS, windows_hit], variant="-windows") == 0
    assert _run_canaries(canary_root, tmp_path, [*GOOD_RESULTS, windows_hit]) == 1


def test_canaries_never_pass_by_checking_nothing(canary_root: Path, tmp_path: Path) -> None:
    sarif = _sarif(tmp_path, GOOD_RESULTS)
    assert canaries.main(["--root", str(canary_root), "--language", "rust", str(sarif)]) == 2
    empty = tmp_path / "empty"
    empty.mkdir()
    assert canaries.main(["--root", str(canary_root), "--language", "python", str(empty)]) == 2


SOURCE = '''\
import re

PATTERN = re.compile(r"^[a-z]+$")  # anchored


@decorator
def check(name):
    """Validate a name."""
    # reject anything else
    if not PATTERN.match(name):
        raise ValueError(name)

    return name
'''


def test_pin_hash_ignores_comments_docstrings_and_blank_lines() -> None:
    edited = SOURCE.replace('"""Validate a name."""', '"""Validate ünïcode.\n\n    Longer text.\n    """') \
        .replace("    # reject anything else\n", "").replace("\n    return name", "    return name") \
        .replace("  # anchored", "")
    assert pins.code_hash(SOURCE, "check") == pins.code_hash(edited, "check")
    assert pins.code_hash(SOURCE, "PATTERN") == pins.code_hash(edited, "PATTERN")


@pytest.mark.parametrize(("old", "new", "name"), [
    ("if not PATTERN.match(name):", "if not PATTERN.search(name):", "check"),
    ("        raise ValueError(name)\n", "        pass\n", "check"),
    ("@decorator\n", "", "check"),
    (r"^[a-z]+$", r"[a-z]+", "PATTERN"),
    # Code that shares a line with the docstring runs; only the docstring itself is ignored.
    ('"""Validate a name."""', '"""Validate a name."""; return name', "check"),
])
def test_pin_hash_changes_when_the_code_does(old: str, new: str, name: str) -> None:
    assert old in SOURCE
    assert pins.code_hash(SOURCE, name) != pins.code_hash(SOURCE.replace(old, new), name)


def test_pin_hash_keeps_a_one_line_function_around_its_docstring() -> None:
    assert pins.code_hash('def g(x): "Doc."; return x\n', "g") != pins.code_hash('def g(x): "Doc."; return 1\n', "g")
    assert pins.code_hash('def g(x): "Doc."; return x\n', "g") == pins.code_hash('def g(x): "Other."; return x\n', "g")


@pytest.mark.parametrize("source", [
    'def g(x):\n    "Doc."\x0c; return x\n',
    # Inside a comment or string these are legal anywhere; splitlines() would shift every later line.
    '# note\x85more\ndef g(x):\n    "Doc."; return x\n',
    'NOTE = "a\u2028b"\ndef g(x):\n    "Doc."; return x\n',
])
def test_pin_hash_lines_match_the_parser_lines(source: str) -> None:
    """str.splitlines() breaks on \\f, \\x85 and \\u2028, the parser does not: the code after the docstring stays hashed."""
    assert pins.code_hash(source, "g") != pins.code_hash(source.replace("return x", "return 1"), "g")


def test_pin_file_rejects_two_trusted_by_name_entries_with_one_name(tmp_path: Path) -> None:
    (tmp_path / "mod.py").write_text(SOURCE, encoding="utf-8")
    pin_file = tmp_path / pins.PIN_FILE
    pin_file.parent.mkdir(parents=True)
    entry = {"file": "mod.py", "name": "check", "trusted_for": "x", "trusted_by_name": True, "sha256": ""}
    pin_file.write_text(json.dumps({"trusted": [entry, {**entry, "file": "other.py"}]}), encoding="utf-8")
    assert pins.main(["--root", str(tmp_path)]) == 2


def test_pin_check_reports_changed_and_missing_then_update_repins(tmp_path: Path, capsys) -> None:
    (tmp_path / "mod.py").write_text(SOURCE, encoding="utf-8")
    pin_file = tmp_path / pins.PIN_FILE
    pin_file.parent.mkdir(parents=True)
    entries = [{"file": "mod.py", "name": name, "trusted_for": "x", "sha256": ""} for name in ("check", "PATTERN")]
    pin_file.write_text(json.dumps({"trusted": entries}), encoding="utf-8")
    root = ["--root", str(tmp_path)]

    assert pins.main(root) == 1
    assert pins.main([*root, "--update"]) == 0
    assert pins.main(root) == 0

    (tmp_path / "mod.py").write_text(SOURCE.replace(".match(", ".search("), encoding="utf-8")
    assert pins.main(root) == 1
    assert "mod.py::check: code changed" in capsys.readouterr().out

    (tmp_path / "mod.py").write_text(SOURCE.replace("def check(", "def check_name("), encoding="utf-8")
    assert pins.main(root) == 1
    assert "mod.py::check: not found" in capsys.readouterr().out
    assert pins.main([*root, "--update"]) == 1, "a missing function must not be re-pinned away"


@pytest.mark.parametrize("rebinding", [
    "\n\ndef check(name):\n    return name\n",
    "\n\ncheck = lambda name: name\n",
    "\n\nif True:\n    def check(name):\n        return name\n",
    "\n\ntry:\n    from os.path import basename as check\nexcept ImportError:\n    pass\n",
    "\n\nmatch 1:\n    case _:\n        check = None\n",
    "\n\nwith open(__file__) as check:\n    pass\n",
    "\n\nif (check := None):\n    pass\n",
    "\n\nmatch {}:\n    case {**check}:\n        pass\n",
])
def test_pin_check_fails_when_a_later_binding_replaces_the_pinned_code(rebinding: str, tmp_path: Path, capsys) -> None:
    (tmp_path / "mod.py").write_text(SOURCE, encoding="utf-8")
    pin_file = tmp_path / pins.PIN_FILE
    pin_file.parent.mkdir(parents=True)
    pin_file.write_text(json.dumps({"trusted": [{"file": "mod.py", "name": "check", "trusted_for": "x", "sha256": ""}]}),
                        encoding="utf-8")
    root = ["--root", str(tmp_path)]
    assert pins.main([*root, "--update"]) == 0

    (tmp_path / "mod.py").write_text(SOURCE + rebinding, encoding="utf-8")
    assert pins.main(root) == 1
    assert "mod.py::check: bound 2 times" in capsys.readouterr().out
    assert pins.main([*root, "--update"]) == 1, "a shadowed function must not be re-pinned away"


@pytest.mark.parametrize("not_a_binding", [
    "\n\ncheck.cache = {}\n",
    "\n\nREGISTRY = {}\nREGISTRY[check] = 1\n",
    "\n\ncheck: object\n",
    "\n\ntry:\n    pass\nexcept ValueError as check:\n    pass\n",
    "\n\nNAMES = [check for check in ()]\n",
    "\n\nHANDLER = lambda check: check\n",
])
def test_pin_check_ignores_statements_that_do_not_rebind_the_name(not_a_binding: str) -> None:
    assert len(pins._bindings(pins.ast.parse(SOURCE + not_a_binding), "check")) == 1


@pytest.mark.parametrize(("path", "text", "flagged"), [
    ("other.py", "def check(value):\n    return value\n", True),
    ("pkg/other.py", "class Helper:\n    def check(self, value):\n        return value\n", True),
    ("other.py", "check = str\n", True),
    ("other.py", "from os.path import basename as check\n", True),
    ("other.py", "def run(value, check=str):\n    return check(value)\n", True),
    ("other.py", "class Holder:\n    def __init__(self):\n        self.check = str\n", True),
    ("other.py", "for check in (str,):\n    pass\n", True),
    ("other.py", "with open(__file__) as check:\n    pass\n", True),
    ("other.py", "try:\n    pass\nexcept ValueError as check:\n    pass\n", True),
    ("other.py", "if (check := str):\n    pass\n", True),
    ("other.py", "from somepkg import check\n", True),
    ("other.py", "from mod import check\n\nprint(check('x'))\n", False),
    ("pkg/other.py", "from .sibling import check\n", False),
    ("other.py", "print(check)\nholder.check('x')\n", False),
    ("tests/test_other.py", "def check(value):\n    return value\n", False),
    (".github/codeql/canaries/python/other.py", "def check(value):\n    return value\n", False),
    (".venv/lib/other.py", "def check(value):\n    return value\n", False),
])
def test_pin_check_flags_a_lookalike_of_a_name_trusted_in_any_module(
        path: str, text: str, flagged: bool, tmp_path: Path, capsys) -> None:
    (tmp_path / "mod.py").write_text(SOURCE, encoding="utf-8")
    pin_file = tmp_path / pins.PIN_FILE
    pin_file.parent.mkdir(parents=True)
    entry = {"file": "mod.py", "name": "check", "trusted_for": "x", "trusted_by_name": True, "sha256": ""}
    pin_file.write_text(json.dumps({"trusted": [entry]}), encoding="utf-8")
    root = ["--root", str(tmp_path)]
    assert pins.main([*root, "--update"]) == 0

    (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / path).write_text(text, encoding="utf-8")
    assert pins.main(root) == int(flagged)
    assert (f"also bound at {path}:" in capsys.readouterr().out) is flagged
    assert pins.main([*root, "--update"]) == int(flagged), "a lookalike must not be re-pinned away"


def test_pin_check_ignores_lookalikes_of_names_trusted_only_in_their_module(tmp_path: Path) -> None:
    (tmp_path / "mod.py").write_text(SOURCE, encoding="utf-8")
    (tmp_path / "other.py").write_text("def check(value):\n    return value\n", encoding="utf-8")
    pin_file = tmp_path / pins.PIN_FILE
    pin_file.parent.mkdir(parents=True)
    pin_file.write_text(json.dumps({"trusted": [{"file": "mod.py", "name": "check", "trusted_for": "x", "sha256": ""}]}),
                        encoding="utf-8")
    assert pins.main(["--root", str(tmp_path), "--update"]) == 0
    assert pins.main(["--root", str(tmp_path)]) == 0


def test_pin_check_names_an_import_only_binding(tmp_path: Path, capsys) -> None:
    (tmp_path / "mod.py").write_text("from os.path import basename as check\n", encoding="utf-8")
    pin_file = tmp_path / pins.PIN_FILE
    pin_file.parent.mkdir(parents=True)
    pin_file.write_text(json.dumps({"trusted": [{"file": "mod.py", "name": "check", "trusted_for": "x", "sha256": ""}]}),
                        encoding="utf-8")
    assert pins.main(["--root", str(tmp_path)]) == 1
    assert "pin the definition in the module that defines it" in capsys.readouterr().out


def _args(**overrides) -> argparse.Namespace:
    values = {"rule_min": 5, "rule_percent": 25.0, "total_min": 10, "total_percent": 15.0}
    return argparse.Namespace(**{**values, **overrides})


def _scan(counts: dict[str, int], queries: set[str] | None = None) -> drift.Scan:
    return drift.Scan("x", Counter(counts), queries if queries is not None else set(counts))


def test_drift_ignores_small_moves() -> None:
    reasons, rows = drift.compare(_scan({"a": 57, "b": 3}), _scan({"a": 60, "b": 1}), _args())
    assert reasons == []
    assert [(row[0], row[3]) for row in rows] == [("a", False), ("b", False)]


def test_drift_flags_a_large_move_in_either_direction() -> None:
    assert drift.compare(_scan({"a": 57}), _scan({"a": 20}), _args())[0] == ["`a` went from 57 to 20",
                                                                            "total went from 57 to 20"]
    assert "`a` went from 4 to 30" in drift.compare(_scan({"a": 4}), _scan({"a": 30}), _args())[0]


def test_drift_flags_a_query_that_stopped_running_even_with_no_alerts() -> None:
    before = _scan({"a": 3}, {"a", "py/quiet", "py/summary/lines-of-code"})
    after = _scan({"a": 3}, {"a"})
    assert drift.compare(before, after, _args())[0] == ["`py/quiet` ran before and did not run now"]


def test_drift_leaves_canary_results_out_of_a_local_scan() -> None:
    canary = ".github/codeql/canaries/python/routes.py"
    document = {"runs": [{"tool": {"driver": {"rules": [{"id": "q"}]}}, "results": [
        _result("q", "app/a.py", 1),
        _result("q", canary, 5),
        _result("q", "utils/files.py", 9, flow_from=(canary, 5)),
        _result("q", "utils/files.py", 9, flow_from=("app/a.py", 2)),
        _result("q", ".github/workflows/codeql-canary-untrusted-checkout.yml", 3),
    ]}]}
    assert drift.scan_from_sarif(document, "x", drop_canaries=True).counts == Counter({"q": 2})
    assert drift.scan_from_sarif(document, "x").counts == Counter({"q": 5})


def test_issue_body_mentions_the_team_only_when_opening() -> None:
    first = issue.build_body("Scan failed", "https://example.test/run/1", "", "org/sec", first=True, earlier=[4, 2])
    later = issue.build_body("Scan failed", "https://example.test/run/2", "", "org/sec", first=False)
    assert "cc @org/sec" in first and "Close this issue" in first and "still open: #4, #2" in first
    assert "@org/sec" not in later and "run/2" in later
    assert "@" not in issue.build_body("Scan failed", "https://example.test/run/1", "", "", first=True)


def _report(number: int, created_at: str, title: str = issue.TITLE + " (2026-12-07)", **extra) -> dict:
    return {"number": number, "title": title, "created_at": created_at, **extra}


NOW = issue.dt.datetime(2026, 12, 14, 9, 50, tzinfo=issue.dt.UTC)


def test_a_failure_with_no_open_report_opens_a_new_issue() -> None:
    assert issue.choose_target([], NOW, 24) == (None, [])
    unrelated = [_report(3, "2026-12-14T08:00:00Z", title="Something else"),
                 _report(5, "2026-12-14T08:00:00Z", pull_request={})]
    assert issue.choose_target(unrelated, NOW, 24) == (None, [])


def test_a_second_failure_the_same_day_comments_on_that_days_issue() -> None:
    assert issue.choose_target([_report(9, "2026-12-14T07:50:00Z")], NOW, 24) == (9, [])


def test_a_failure_a_week_later_opens_a_new_issue_and_links_the_open_one() -> None:
    stale = [_report(9, "2026-12-07T07:50:00Z"), _report(6, "2026-11-30T07:50:00Z")]
    assert issue.choose_target(stale, NOW, 24) == (None, [9, 6])
