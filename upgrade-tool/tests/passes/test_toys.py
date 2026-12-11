"""Two target spans, with each pass interleaving two phases around another routine."""

import os
import sqlite3
import subprocess
import sys
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import create_autospec

import pytest

from hermes_upgrade.engine import api
from hermes_upgrade.engine.api import Migration, StepContext, UpgradeError
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import recover, run
from hermes_upgrade.lib import yamlio
from hermes_upgrade.passes.api import Binding, Group, Member, Pass, PassState, Registry, Slot, Variant

OLD, NEW = "0.20.1", "0.20.2"
DESCRIPTIONS = {
    "yaml": Pass("yaml", "each-home", "yaml document", "fixed", "toy.yaml"),
    "sql": Pass("sql", "each-home", "sqlite connection", "fixed", "toy.db"),
    "family": Pass("family", "each-home", "yaml document", "family", "boards/*.yaml"),
}


@dataclass
class Memory:
    original: int
    trace: str = ""


type Work = yamlio.Document | sqlite3.Connection


def value(work: Work) -> int:
    if isinstance(work, sqlite3.Connection):
        return work.execute("pragma user_version").fetchone()[0]
    return yamlio.get(work, ("stamp",), 0)


@contextmanager
def document(
    ctx: StepContext, member: Member, write: bool, machine
) -> Iterator[tuple[yamlio.Document, Memory]]:
    doc = yamlio.load(member.home.read_text(member.key))
    yield doc, Memory(value(doc))
    if write:
        member.home.write_text(member.key, yamlio.dump(doc))


@contextmanager
def database(
    ctx: StepContext, member: Member, write: bool, machine
) -> Iterator[tuple[sqlite3.Connection, Memory]]:
    db = member.home.store(member.key) if write else member.home.store_reader(member.key)
    yield db, Memory(value(db))


def variants(name: str, since: str, stamp: int) -> tuple[Variant, Variant]:
    def start(work: Work, state: PassState[Memory]) -> None:
        assert state.target == (OLD if stamp == 1 else NEW)
        assert state.extra.original == value(work)
        state.extra.trace += "start"

    def middle(work: Work, state: PassState[Memory]) -> None:
        assert state.extra.trace == "start"
        state.extra.trace += "middle"
        if value(work) < stamp:
            if isinstance(work, sqlite3.Connection):
                work.execute(f"pragma user_version = {stamp}")
            else:
                yamlio.set_value(work, ("stamp",), stamp)

    def finish(work: Work, state: PassState[Memory]) -> None:
        assert state.extra.trace == "startmiddle"
        assert value(work) == stamp > state.extra.original

    return (
        Variant(name, since, lambda w, s: False, phases={"start": start, "finish": finish}),
        Variant(name + "-middle", since, lambda w, s: value(w) < stamp, run=middle),
    )


def toys(*, incomplete: bool = False, paired: bool = False) -> Registry:
    plans = {}
    routines = []
    for target, since, stamp in [(OLD, "0.20.0", 1), (NEW, NEW, 2)]:
        plans[target] = {}
        for name in DESCRIPTIONS:
            plans[target][name] = (
                Slot(name, "start", since),
                Slot(name + "-middle", None, since),
                Slot(name, "finish", since),
            )
            routines.extend(variants(name, since, stamp))
    bindings = {
        "yaml": Binding(document, writes=(lambda ctx, m: [Member(ctx.root, "shared")]) if paired else None),
        "sql": Binding(
            database,
            groups={t: (Group("sql/start", "sql/finish", "atomic", "toy:database:1"),) for t in plans},
        ),
        "family": Binding(
            document, members=lambda ctx: (Member(ctx.home, p) for p in ctx.home.glob("boards/*.yaml"))
        ),
    }
    return Registry(plans, DESCRIPTIONS, bindings, routines[:-1] if incomplete else routines)


def later_than(home: str, datum: str, target: str) -> bool:
    return (home, datum) in {("root", "boards/a.yaml"), ("root", "shared")}


def make_reporter():
    return create_autospec(api.Reporter, instance=True)


def homes(root: Path) -> tuple[Path, Path]:
    return root, root / "profiles/alice"


def seed(root: Path) -> None:
    for home in homes(root):
        (home / "boards").mkdir(parents=True)
        for name in ("toy.yaml", "boards/a.yaml", "boards/b.yaml", "boards/c.yaml"):
            (home / name).write_bytes(b"stamp: 0\n")
        with closing(sqlite3.connect(home / "toy.db")) as db:
            db.execute("pragma user_version = 0")


def execute(root: Path, target: str, reporter: api.Reporter, *, paired: bool = False):
    migration = Migration("0.20.0" if target == OLD else OLD, target, toys(paired=paired).steps(target))
    evidence = create_autospec(api.Evidence, instance=True)
    evidence.later_than.side_effect = later_than
    return run(discover(root), [migration], reporter=reporter, evidence=evidence)


def check(root: Path, stamp: int) -> None:
    for home in homes(root):
        with closing(sqlite3.connect(home / "toy.db")) as db:
            assert value(db) == stamp
        for name in ("toy.yaml", "boards/a.yaml", "boards/b.yaml", "boards/c.yaml"):
            expected = 0 if home == root and name == "boards/a.yaml" else stamp
            assert (home / name).read_bytes() == f"stamp: {expected}\n".encode()


def test_spans_and_convergence(tmp_path: Path) -> None:
    seed(tmp_path)
    for target, stamp in [(OLD, 1), (NEW, 2), (OLD, 2)]:
        execute(tmp_path, target, make_reporter())
        check(tmp_path, stamp)
        reporter = make_reporter()
        paths = [p for h in homes(tmp_path) for p in (h / "toy.yaml", h / "toy.db", *h.glob("boards/*"))]
        before = [(p.read_bytes(), p.stat().st_mtime_ns) for p in paths]
        execute(tmp_path, target, reporter)
        assert [c.kwargs["skipped"] for c in reporter.step_finished.call_args_list] == [True] * 6
        assert [(p.read_bytes(), p.stat().st_mtime_ns) for p in paths] == before


def test_missing_variant() -> None:
    registry = toys(incomplete=True)
    assert registry.coverage()[NEW].missing_slots == (Slot("family-middle", None, NEW),)
    with pytest.raises(UpgradeError, match=r"family-middle.*0\.20\.2.*target 0\.20\.2"):
        registry.steps(NEW)


def test_no_phase_or_span_fallback() -> None:
    registry = toys()
    with pytest.raises(UpgradeError, match=r"yaml/unknown@0\.20\.0 for target 0\.20\.1"):
        registry.resolve(OLD, Slot("yaml", "unknown", "0.20.0"))
    with pytest.raises(UpgradeError, match=r"yaml/start@0\.20\.1 for target 0\.20\.2"):
        registry.resolve(NEW, Slot("yaml", "start", OLD))


def test_datum_kind_controls_member_enumeration() -> None:
    fixed = Pass("yaml", "each-home", "yaml document", "fixed", "this and that.yaml")
    assert Binding(document).step(OLD, fixed, ()).datum == fixed.datum
    assert Binding(document, writes=lambda ctx, m: ()).step(OLD, fixed, ()).datum == fixed.datum
    for spec in (DESCRIPTIONS["family"], Pass("tree", "root", "file tree", "tree", "boards")):
        with pytest.raises(UpgradeError, match="supply members"):
            Binding(document).step(OLD, spec, ())
        assert Binding(document, members=lambda ctx: ()).step(OLD, spec, ()).datum is None


def test_second_datum_veto(tmp_path: Path) -> None:
    seed(tmp_path)
    result = execute(tmp_path, NEW, make_reporter(), paired=True)
    assert [item.home for item in result.owed] == ["root", "profile:alice"]
    for home in homes(tmp_path):
        assert (home / "toy.yaml").read_bytes() == b"stamp: 0\n"


def test_roll_forward(tmp_path: Path) -> None:
    seed(tmp_path)
    child = subprocess.run(
        [sys.executable, __file__, tmp_path],
        timeout=30,
        capture_output=True,
        env={**os.environ, "HERMES_UPGRADE_CRASH_IN_OP": "0"},
    )
    assert child.returncode == 70, child.stderr
    result = recover(discover(tmp_path), reporter=make_reporter())
    assert result and result.outcome == "completed"
    check(tmp_path, 2)


if __name__ == "__main__":
    execute(Path(sys.argv[1]), NEW, make_reporter())
