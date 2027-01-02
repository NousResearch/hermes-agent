"""Contracts of ``agent.compaction.types`` and of the strict code-health targets its package is held to.

The exhaustiveness tests run the pinned ty on real consumers: one per union that handles every variant, and
one per variant that forgets it. The ratchet tests judge real commits with the real engine.
"""

from __future__ import annotations

import ast
import json
import shutil
import subprocess
import sys
from dataclasses import FrozenInstanceError, fields
from pathlib import Path
from typing import get_args

import pytest
from hypothesis import given, strategies as st

from agent.compaction import types as ct
from agent.compaction.policy import CompactionPolicy
from scripts.ci.lint_baseline import pinned_ty_version, resolve_ty
from scripts.code_health.cli import run
from scripts.code_health.config import STRICT_TARGETS, TARGETS, targets_for

REPO = Path(__file__).resolve().parents[3]
SOURCE = REPO / "agent" / "compaction" / "types.py"
UNIONS = {
    "CompactionMode": ("LocalSummaryMode", "NativeServerMode", "PreparedAheadMode"),
    "AdmissionVerdict": ("Proceed", "CompactNow", "WaitInFlight", "Refuse"),
    "CompactionOutcome": ("Committed", "Deferred", "SkippedNoOp", "Failed"),
    "LockResult": ("Acquired", "HeldByOther", "StoreUnavailable"),
    "CommitResult": ("CommitApplied", "CommitStaleLease", "CommitStoreError"),
    "TranscriptRow": ("UserRow", "AssistantRow", "ToolCallRow", "ToolResultRow", "SummaryRow"),
}
TRIGGERS = ("preflight", "post_tool", "overflow_413", "manual", "idle")


# --- the types ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("union", UNIONS)
def test_each_union_is_closed_over_frozen_slotted_variants_with_distinct_tags(union):
    variants = get_args(getattr(ct, union))
    assert tuple(v.__name__ for v in variants) == UNIONS[union]
    tags = []
    for variant in variants:
        assert variant.__dataclass_params__.frozen and "__slots__" in vars(variant)
        [tag] = [f for f in fields(variant) if f.name == "kind"]
        assert not tag.init  # a caller cannot mislabel a variant
        tags.append(tag.default)
    assert len(set(tags)) == len(tags)


def test_a_value_carries_its_tag_and_cannot_be_changed():
    lease = ct.Acquired(holder="a", expires_at=1.0)
    assert lease.kind == "acquired" and lease == ct.Acquired("a", 1.0)
    with pytest.raises(FrozenInstanceError):
        lease.holder = "b"  # ty: ignore[invalid-assignment]


def test_the_module_needs_only_the_standard_library_and_never_any():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    imported = {alias.name for n in ast.walk(tree) if isinstance(n, ast.Import) for alias in n.names}
    imported |= {n.module or "." for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert {name.split(".")[0] for name in imported} <= sys.stdlib_module_names
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert not names & {"Any", "getattr", "hasattr", "cast"}


def test_only_an_unchanged_admission_sends():
    assert ct.may_send(ct.Proceed())
    for held in (ct.CompactNow("preflight", ct.LocalSummaryMode()), ct.WaitInFlight("h"), ct.Refuse("r", False)):
        assert not ct.may_send(held)


def test_an_unreadable_lock_store_never_yields_a_lease():
    lease = ct.Acquired("me", 1.0)
    assert ct.held_lease(lease) is lease
    assert ct.held_lease(ct.HeldByOther(None)) is None
    assert ct.held_lease(ct.StoreUnavailable("database is locked")) is None


def test_only_a_proven_rollback_or_a_lost_lease_leaves_the_store_unchanged():
    assert ct.store_may_have_changed(ct.CommitApplied(3))
    assert ct.store_may_have_changed(ct.CommitStoreError("disk I/O error", rolled_back=False))
    assert not ct.store_may_have_changed(ct.CommitStoreError("disk I/O error", rolled_back=True))
    assert not ct.store_may_have_changed(ct.CommitStaleLease(None))


def test_impossible_values_are_refused():
    for build in (lambda: ct.ToolCallRow((), ""), lambda: ct.PreparedAheadMode(0),
                  lambda: ct.ContextBudget(0, 0, 1), lambda: ct.ContextBudget(100, -1, 50),
                  lambda: ct.ContextBudget(100, 60, 41), lambda: ct.ContextBudget(True, 0, 1)):
        with pytest.raises(ValueError):
            build()


@given(window=st.integers(1, 2_000_000), reserve=st.integers(0, 200_000), tokens=st.integers(0, 2_500_000))
def test_a_budget_agrees_with_the_policy_it_is_read_from(window, reserve, tokens):
    policy = CompactionPolicy.from_config({"agent": {"max_tokens": reserve}}, window)
    budget = ct.ContextBudget(policy.context_length, policy.context_length - policy.input_window, policy.threshold)
    assert budget.input_window == policy.input_window
    assert budget.over_threshold(tokens) == (tokens >= policy.threshold)
    assert budget.fits(tokens) == (tokens + budget.output_reserve <= budget.context_window)
    assert budget.fits(tokens) or budget.over_threshold(tokens)  # never too big to send yet too small to compact


# --- ty rejects a consumer that misses a variant -----------------------------------------------------


def _consumer(union: str, arms: list[str]) -> str:
    cases = "".join(f"        case {arm}:\n            return {i}\n" for i, arm in enumerate(arms))
    return ("from typing import assert_never\n\nfrom agent.compaction.types import *\n\n\n"
            f"def consume(value: {union}) -> int:\n    match value:\n{cases}"
            "        case _:\n            assert_never(value)\n")


def _ty(root: Path) -> dict[str, list[tuple[str, str]]]:
    """``file -> [(rule, message)]`` from the pinned ty over ``root``."""
    argv = [*resolve_ty(pinned_ty_version(REPO)), "check", "--project", str(root), "--python-version", "3.13",
            "--output-format", "gitlab", "--exit-zero"]
    proc = subprocess.run(argv, cwd=root, capture_output=True, text=True, encoding="utf-8",
                          stdin=subprocess.DEVNULL, timeout=120, check=False)
    assert proc.returncode == 0, proc.stderr
    found: dict[str, list[tuple[str, str]]] = {}
    for row in json.loads(proc.stdout):
        found.setdefault(Path(row["location"]["path"]).name, []).append((row["check_name"], row["description"]))
    return found


def test_ty_accepts_exhaustive_consumers_and_names_each_forgotten_variant(tmp_path):
    package = tmp_path / "agent" / "compaction"
    package.mkdir(parents=True)
    for init in (package.parent / "__init__.py", package / "__init__.py"):
        init.write_text("", encoding="utf-8")
    shutil.copy(SOURCE, package / "types.py")
    arms = {union: {v: f"{v}()" for v in variants} for union, variants in UNIONS.items()}
    arms["CompactionTrigger"] = {t: f'"{t}"' for t in TRIGGERS}
    forgotten = {}
    for union, by_name in arms.items():
        (tmp_path / f"whole_{union}.py").write_text(_consumer(union, list(by_name.values())), encoding="utf-8")
        for name in by_name:
            rest = [arm for other, arm in by_name.items() if other != name]
            (tmp_path / f"without_{name}.py").write_text(_consumer(union, rest), encoding="utf-8")
            forgotten[f"without_{name}.py"] = name

    found = _ty(tmp_path)

    # Nothing in types.py or in a consumer that handles every variant; exactly one error in each other file.
    assert set(found) == set(forgotten), found
    for file, name in forgotten.items():
        [(rule, message)] = found[file]
        assert "type-assertion-failure" in rule and name in message, (file, rule, message)


# --- strict code-health targets ----------------------------------------------------------------------


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True,
                          encoding="utf-8", timeout=60).stdout.strip()


def _commit(repo: Path, files: dict[str, str]) -> str:
    for rel, text in files.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "step")
    return _git(repo, "rev-parse", "HEAD")


def _branches(name: str, count: int) -> str:
    return f"def {name}(x):\n" + "".join(f"    if x == {i}:\n        return {i}\n" for i in range(count))


def _long(name: str, lines: int) -> str:
    return f"def {name}(x):\n" + "    x += 1\n" * (lines - 1)


def _nested(name: str, depth: int) -> str:
    return f"def {name}(x):\n" + "".join("    " * i + "while x:\n" for i in range(1, depth + 1)) + "    " * (depth + 1) + "x -= 1\n"


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    (root / "scripts" / "ci").mkdir(parents=True)
    shutil.copy(REPO / "pyproject.toml", root / "pyproject.toml")
    shutil.copy(REPO / "scripts/ci/profile_scope_patterns.json", root / "scripts/ci/")
    _git(root, "init", "-q", "-b", "main")
    _git(root, "config", "user.email", "t@example.com")
    _git(root, "config", "user.name", "t")
    return root


def _judge(repo: Path, base: str, files: dict[str, str], capsys) -> tuple[int, str]:
    head = _commit(repo, files)
    code = run(repo, base, head)
    _git(repo, "reset", "-q", "--hard", base)
    return code, capsys.readouterr().out


def test_every_compaction_module_is_strict_and_nothing_else_is():
    strict = STRICT_TARGETS["agent/compaction"]
    modules = [p.relative_to(REPO).as_posix() for p in (REPO / "agent/compaction").rglob("*.py")]
    # Most of these were moved in from agent/; matching their pre-move path would miss them.
    assert "agent/compaction/context_compressor.py" in modules
    assert all(targets_for(path) == strict for path in modules)
    for path in ("agent/turn_loop.py", "agent/compaction_other.py", "tests/agent/compaction/test_x.py",
                 "plugins/x/agent/compaction/a.py"):
        assert targets_for(path) is TARGETS
    assert all(strict[metric] < TARGETS[metric] for metric in TARGETS)


@pytest.mark.parametrize("metric, bloated", [
    ("CC 12 > target 10", _branches("bloated", 11)),
    ("FUNC_LINES 81 > target 80", _long("bloated", 81)),
    ("NESTING 5 > target 4", _nested("bloated", 5)),
    ("lines 501 > target 500", "X = 1\n" * 501),
])
def test_new_compaction_code_must_meet_the_strict_target(repo, capsys, metric, bloated):
    base = _commit(repo, {"agent/compaction/a.py": "X = 1\n", "agent/b.py": "X = 1\n"})
    for path in ("agent/compaction/new.py", "agent/compaction/turn/new.py"):
        code, out = _judge(repo, base, {path: bloated}, capsys)
        assert code == 1 and metric in out, out
    code, out = _judge(repo, base, {"agent/new.py": bloated}, capsys)
    assert code == 0, out  # the rest of the tree keeps the repo-wide targets


def test_compaction_code_at_the_strict_target_passes(repo, capsys):
    base = _commit(repo, {"agent/compaction/a.py": "X = 1\n"})
    at_target = "\n\n".join((_branches("a", 9), _long("b", 80), _nested("c", 4)))
    at_target += "\n" * (500 - len(at_target.splitlines()))
    assert len(at_target.splitlines()) == 500
    code, out = _judge(repo, base, {"agent/compaction/new.py": at_target}, capsys)
    assert code == 0, out


def test_existing_oversized_compaction_code_may_shrink_or_move_but_not_grow(repo, capsys):
    path = "agent/compaction/a.py"
    filler = "X = 1\n" * 520
    base = _commit(repo, {path: filler + _branches("old", 14), "agent/b.py": _branches("elsewhere", 14)})
    for ok in ({path: filler + _branches("old", 13)},
               {path: filler, "agent/compaction/moved.py": _branches("old", 14)},
               {"agent/b.py": "", "agent/compaction/moved.py": _branches("elsewhere", 14)}):
        code, out = _judge(repo, base, ok, capsys)
        assert code == 0, out
    code, out = _judge(repo, base, {path: filler + _branches("old", 15)}, capsys)
    assert code == 1 and "CC 16 > 15, its value on main (over target 10" in out, out
    assert "lines 551 > 549, its value on main (over target 500" in out, out
