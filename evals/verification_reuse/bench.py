"""Verification-reuse benchmark: when may a passing check be reused instead of re-run?

Drives the REAL verify-on-stop ledger (``agent/verification_evidence.py``) and turn-end nudge
(``agent/verification_stop.py``) of the checkout given by ``--tree`` against small fixture
workspaces whose check really runs (``scripts/run_tests.sh`` -> ``check.py``). Each scenario:

1. runs the check once and records it, as the terminal tool does;
2. applies the scenario's changes: file-tool writes (recorded with ``mark_workspace_edited``,
   the file tools' own call) and/or out-of-band writes (terminal ``sed -i``, ``git checkout``,
   another process: no marker);
3. asks for the turn-end nudge exactly as the loop does. A nudge means the agent re-runs the
   check (one tool call, its output enters context); no nudge means the ledger's status is
   what the agent may claim;
4. runs the check once more, unrecorded, as ground truth for the final content.

Reported per policy (``--tree`` = a main checkout vs this branch):

Ground truth is independent of the code under test: a hash of every file the check could read
(git-ignored ones included, ``.git`` excluded) at each recorded run versus now, plus the check's
own exit status on the final bytes.

* ``final_correct``   — the ledger ends on the check's real result when its last recorded run saw
  these exact bytes, and on "not verified" (stale/unverified) otherwise.
* ``false_pass``      — the ledger ends on "passed" while the check now fails.
* ``unsafe_reuse``    — the bytes changed since the check, yet the ledger says passed at the stop.
* ``redundant_check`` — a re-run was demanded although the checked bytes are unchanged.
* ``unchanged_but_unverified`` — the bytes are unchanged, yet the ledger ends on "not verified".
* usage, kept separate: ``tool_calls`` (check re-runs), ``nudge_input_tokens`` (the synthetic
  follow-up appended after the cached prefix, so all uncached), ``check_output_tokens`` (the
  re-run's tool result entering context). Both policies append only; neither touches the cached
  prefix, so cache reads are identical by construction. The model's own reply to a nudge needs
  a live model and is NOT measured here.

Usage (from a checkout root, the checkout's own interpreter)::

    python evals/verification_reuse/bench.py --tree <checkout> --scratch <dir> --out result.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

CHECK = "scripts/run_tests.sh"
RUN_TESTS_SH = '#!/bin/sh\nexec "${PYTHON:-python3}" check.py\n'
CHECK_PY = '''\
import importlib.util, pathlib, sys
root = pathlib.Path(__file__).parent
env = dict(l.split("=", 1) for l in (root / ".env").read_text().split() if "=" in l)
spec = importlib.util.spec_from_file_location("app", root / "app.py"); app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)
failures = []
if app.VALUE != 1: failures.append(f"VALUE == {app.VALUE}, expected 1")
if env.get("MODE") != "a": failures.append(f"MODE == {env.get('MODE')}, expected a")
for test in sorted(root.glob("test_*.py")):
    ns = {}; exec(test.read_text(), ns)
    for name, fn in ns.items():
        if name.startswith("test_"):
            try: fn()
            except AssertionError as exc: failures.append(f"{test.name}::{name} {exc}")
print("\\n".join(failures) or "all checks passed"); sys.exit(1 if failures else 0)
'''


def content_snapshot(root: Path) -> str:
    """Independent oracle: every file the check could read (ignored ones too), ``.git`` excluded."""
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file() and ".git" not in p.relative_to(root).parts):
        digest.update(str(path.relative_to(root)).encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


@dataclass
class Ctx:
    root: Path
    sid: str = "s"
    tool_paths: list[str] = field(default_factory=list)
    checked: str = ""  # content_snapshot at the last recorded check

    def tool_write(self, rel: str, text: str) -> None:
        from agent.verification_evidence import mark_workspace_edited
        (self.root / rel).write_text(text)
        mark_workspace_edited(session_id=self.sid, cwd=self.root, paths=[str(self.root / rel)])
        self.tool_paths.append(str(self.root / rel))

    def oob_write(self, rel: str, text: str) -> None:
        (self.root / rel).write_text(text)

    def git(self, *args: str) -> None:
        subprocess.run(["git", "-C", str(self.root), "-c", "user.name=bench", "-c", "user.email=bench@example.invalid",
                        *args], check=True, capture_output=True, timeout=60)


def run_check(root: Path) -> tuple[int, str]:
    proc = subprocess.run(["sh", CHECK], cwd=root, capture_output=True, text=True, encoding="utf-8",
                          env={**os.environ, "PYTHON": sys.executable, "PYTHONDONTWRITEBYTECODE": "1"},
                          timeout=60, check=False)
    return proc.returncode, proc.stdout + proc.stderr


def record_check(ctx: Ctx, sid: str | None = None) -> str:
    from agent.verification_evidence import record_terminal_result
    rc, out = run_check(ctx.root)
    ctx.checked = content_snapshot(ctx.root)
    record_terminal_result(command=CHECK, cwd=ctx.root, session_id=sid or ctx.sid, exit_code=rc, output=out)
    return out


@dataclass(frozen=True)
class Scenario:
    name: str
    act: Callable[[Ctx], object]
    git: bool = True


def _other_session_verify_then_oob(ctx: Ctx) -> None:
    from agent.verification_evidence import record_verify_run
    ctx.tool_write("app.py", "VALUE = 2\n")
    ctx.tool_write("app.py", "VALUE = 1\n")  # session s edited; another session's verify passes after
    rc, out = run_check(ctx.root)
    ctx.checked = content_snapshot(ctx.root)
    record_verify_run(root=ctx.root, session_id="other", ok=rc == 0, output=out)
    ctx.oob_write("app.py", "VALUE = 5\n")  # then the content moved on without any marker


SCENARIOS = (
    Scenario("rewrite_same_bytes", lambda c: c.tool_write("app.py", "VALUE = 1\n")),
    Scenario("edit_then_revert", lambda c: (c.tool_write("app.py", "VALUE = 2\n"),
                                                   c.tool_write("app.py", "VALUE = 1\n"))),
    Scenario("touch_two_files_same_bytes", lambda c: (c.tool_write("app.py", "VALUE = 1\n"),
                                                             c.tool_write("util.py", "HELPER = 0\n"))),
    Scenario("benign_edit_via_tool", lambda c: c.tool_write("util.py", "HELPER = 0  # tidy\n")),
    Scenario("breaking_edit_via_tool", lambda c: c.tool_write("app.py", "VALUE = 2\n")),
    Scenario("breaking_edit_out_of_band", lambda c: c.oob_write("app.py", "VALUE = 3\n")),
    Scenario("oob_break_plus_benign_tool_edit", lambda c: (c.oob_write("app.py", "VALUE = 3\n"),
                                                                 c.tool_write("util.py", "HELPER = 1\n"))),
    Scenario("new_failing_untracked_test",
             lambda c: c.oob_write("test_new.py", "def test_new():\n    assert False, 'new test fails'\n")),
    Scenario("git_checkout_older_commit", lambda c: c.git("checkout", "-q", "HEAD~1")),
    Scenario("empty_commit_same_content", lambda c: c.git("commit", "-q", "--allow-empty", "-m", "note")),
    Scenario("ignored_input_via_tool", lambda c: c.tool_write(".env", "MODE=b\n")),
    Scenario("ignored_input_out_of_band", lambda c: c.oob_write(".env", "MODE=b\n")),
    Scenario("stale_shared_verify_receipt", _other_session_verify_then_oob),
    Scenario("non_git_rewrite_same_bytes", lambda c: c.tool_write("app.py", "VALUE = 1\n"), git=False),
    Scenario("non_git_breaking_edit_via_tool", lambda c: c.tool_write("app.py", "VALUE = 2\n"), git=False),
)


def make_workspace(root: Path, *, git: bool) -> None:
    (root / "scripts").mkdir(parents=True)
    files = {"pyproject.toml": "[project]\nname = 'bench'\n", CHECK: RUN_TESTS_SH, "check.py": CHECK_PY,
             "app.py": "VALUE = 1\n", "util.py": "HELPER = 0\n", ".env": "MODE=a\n", ".gitignore": ".env\n"}
    for rel, text in files.items():
        (root / rel).write_text(text)
    if git:
        ctx = Ctx(root)
        ctx.git("init", "-q")
        ctx.git("add", ".")
        ctx.git("commit", "-qm", "base")
        (root / "util.py").write_text("HELPER = 0  # tidy\n")
        ctx.git("commit", "-qam", "tidy")
        (root / "util.py").write_text("HELPER = 0\n")
        ctx.git("commit", "-qam", "untidy")  # HEAD~1 differs only in util.py, so checkout changes bytes


def run_scenario(sc: Scenario, scratch: Path) -> dict:
    from agent.model_metadata import estimate_tokens_rough
    from agent.verification_evidence import verification_status
    from agent.verification_stop import build_verify_on_stop_nudge

    base = scratch / sc.name
    shutil.rmtree(base, ignore_errors=True)
    os.environ["HERMES_HOME"] = str(base / "hermes-home")
    root = base / "ws"
    make_workspace(root, git=sc.git)
    ctx = Ctx(root)
    record_check(ctx)
    sc.act(ctx)

    unchanged_at_stop = content_snapshot(root) == ctx.checked
    status_at_stop = verification_status(session_id=ctx.sid, cwd=root)["status"]
    nudge = build_verify_on_stop_nudge(session_id=ctx.sid, changed_paths=ctx.tool_paths)
    usage = {"tool_calls": 0, "nudge_input_tokens": 0, "check_output_tokens": 0}
    if nudge:
        out = record_check(ctx)
        usage = {"tool_calls": 1, "nudge_input_tokens": estimate_tokens_rough(nudge),
                 "check_output_tokens": estimate_tokens_rough(out)}
    final = verification_status(session_id=ctx.sid, cwd=root)["status"]
    truth_rc, _ = run_check(root)
    truth = "passed" if truth_rc == 0 else "failed"
    # The check is deterministic in its inputs, so the honest ledger answer is the check's own
    # result when the last recorded run saw these exact bytes, and "not verified" otherwise.
    expected = truth if content_snapshot(root) == ctx.checked else "stale"
    return {
        "scenario": sc.name, "content_changed": not unchanged_at_stop, "status_at_stop": status_at_stop,
        "nudged": bool(nudge), "final_status": final, "truth": truth, "expected_final": expected,
        "final_correct": (final if final in ("passed", "failed") else "stale") == expected,
        "false_pass": final == "passed" and truth == "failed",
        "unsafe_reuse": not unchanged_at_stop and status_at_stop == "passed",
        "redundant_check": unchanged_at_stop and bool(nudge),
        "unchanged_but_unverified": unchanged_at_stop and final not in ("passed", "failed"), **usage,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tree", required=True, help="checkout whose agent/ code is measured")
    parser.add_argument("--scratch", required=True, help="empty dir for fixture workspaces and ledgers")
    parser.add_argument("--out", help="write the JSON result here")
    args = parser.parse_args()
    sys.path.insert(0, str(Path(args.tree).resolve()))
    os.environ["HERMES_VERIFY_ON_STOP"] = "1"
    scratch = Path(args.scratch).resolve()
    rows = [run_scenario(sc, scratch) for sc in SCENARIOS]
    totals = {key: sum(int(r[key]) for r in rows) for key in (
        "final_correct", "false_pass", "unsafe_reuse", "redundant_check", "unchanged_but_unverified",
        "tool_calls", "nudge_input_tokens", "check_output_tokens")}
    result = {"tree": str(Path(args.tree).resolve()), "scenarios": len(rows), "totals": totals, "rows": rows}
    text = json.dumps(result, indent=1)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
