"""Review pane on a change that fixes a function and deletes an assertion.

Builds a throwaway repo (under $TMPDIR) whose working tree fixes `add()`, deletes one
assertion from its test, and renames a fixture in another test. Opens Review on it,
selects the test file's diff, then turns on the test-changes filter where it exists.

    just desktop-rig shoot scripts/desktop_rig/scenarios/review_test_changes.py \\
        --expect "head.flags=1" --expect "head.summary=2 test files changed · 1 to check"
"""

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

FILES = {
    "src/calc.py": "def add(a, b):\n    return a - b\n",
    "tests/test_calc.py": (
        "from src.calc import add\n\n\ndef test_add():\n    assert add(1, 2) == 3\n    assert add(-1, 1) == 0\n"
    ),
    "tests/test_totals.py": (
        "def test_total(numbers):\n    assert sum(numbers) == 6\n    assert len(numbers) == 3\n"
    ),
}

EDITS = {
    "src/calc.py": "def add(a, b):\n    return a + b\n",
    "tests/test_calc.py": "from src.calc import add\n\n\ndef test_add():\n    assert add(1, 2) == 3\n",
    "tests/test_totals.py": "def test_total(values):\n    assert sum(values) == 6\n    assert len(values) == 3\n",
}


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=rig", "-c", "user.email=rig@example.invalid", "-c", "commit.gpgsign=false", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        timeout=30,
    )


def make_repo() -> Path:
    repo = Path(tempfile.mkdtemp(prefix="review-tests-", dir=os.environ.get("TMPDIR")))
    _git(repo, "init", "-q", "-b", "main")
    for name, text in FILES.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text, encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "seed")
    for name, text in EDITS.items():
        (repo / name).write_text(text, encoding="utf-8")
    return repo


ROWS = """[...document.querySelectorAll('[data-slot="review-pane"] [aria-selected]')].map(e => e.innerText.split('\\n')[0])"""


def run(leg):
    leg.switch_machine(None)
    leg.dismiss_first_run()
    repo = make_repo()
    # A re-shoot reuses the window, so clear a tests-only filter an earlier attempt left on (absent on main).
    leg.eval(
        """(async () => { try { (await import('/src/store/review-tests.ts')).$reviewTestsOnly.set(false) }
          catch { /* main has no filter */ } })()"""
    )
    leg.eval(
        f"""(async () => {{ const r = await import('/src/store/review.ts');
          r.$reviewScope.set('uncommitted'); r.revealReview({json.dumps(str(repo))}) }})()"""
    )
    leg.wait_for(f"{ROWS}.length === 3", 30, "three changed files listed")
    time.sleep(1.5)  # let the test-file scan land where it exists

    leg.eval(
        """(async () => { const r = await import('/src/store/review.ts');
          const f = r.$reviewFiles.get().find(f => f.path === 'tests/test_calc.py'); await r.selectReviewFile(f) })()"""
    )
    leg.wait_for("""!!document.querySelector('[data-slot="review-diff"]')""", 20, "diff open")
    time.sleep(1)

    leg.record("rows", leg.eval(ROWS))
    leg.record("flags", leg.eval("""document.querySelectorAll('[data-slot="review-test-flag"]').length"""))
    leg.record("flag_label", leg.dom_text('[data-slot="review-test-flag"]') or leg.eval(
        """document.querySelector('[data-slot="review-test-flag"]')?.getAttribute('aria-label') ?? null"""
    ))
    leg.record("summary", leg.dom_text('[data-slot="review-tests-summary"]'))
    leg.record("selected_signals", leg.dom_text('[data-slot="review-test-signals"]'))
    leg.shot("review-assertion-deleted")

    toggle = """document.querySelector('[data-slot="review-pane"] button[aria-label="Show only test changes"]')"""
    if leg.eval(f"!!{toggle}"):
        leg.eval(f"{toggle}.click()")
        leg.wait_for(f"{ROWS}.length === 2", 10, "tests-only filter")
        time.sleep(0.8)
        leg.record("rows_tests_only", leg.eval(ROWS))
        leg.shot("review-tests-only")
    else:
        leg.record("rows_tests_only", None)
