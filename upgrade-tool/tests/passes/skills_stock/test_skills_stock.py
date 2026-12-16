"""No DRIVER sync witnesses: exercise tagged inputs through the real engine."""

import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import harness
import pytest

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.detect.report import Datum
from hermes_upgrade.engine import api
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import recover, run
from hermes_upgrade.lib.writers import POSIX, WINDOWS
from hermes_upgrade.passes import plan
from hermes_upgrade.passes.api import PassState, Registry
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.skills_stock import BINDING, VARIANTS, save
from hermes_upgrade.passes.skills_stock_memory import Memory

KEY = "skills/.bundled_manifest"
PASS = "skills-stock"
PLANS = {r: {PASS: plan.PLANS[r][PASS]} for r in RELEASES[1:]}


def execute(root, target="1.0.2", *, override=None, holds=(), later=False, windows=False, debt=False):
    machine = replace(
        Machine.current(),
        family="win32" if windows else "linux",
        umask=0o027,
        platform=WINDOWS if windows else POSIX,
        managed_file=lambda name: None,
        hermes_env=lambda name: override if name == "HERMES_BUNDLED_SKILLS" else None,
    )
    reg = Registry(PLANS, plan.PASSES, {PASS: replace(BINDING, machine=machine)}, VARIANTS)
    migration = api.Migration(RELEASES[RELEASES.index(target) - 1], target, reg.steps(target), holds=holds)
    reporter = Mock(spec=api.Reporter)
    installation = discover(root)
    evidence = detect(installation)
    if later:
        evidence = replace(evidence, data=(Datum("root", KEY, "known", "1.0.2", None, ()), *evidence.data))
    result = run(installation, [migration], reporter=reporter, evidence=evidence)
    if debt:
        assert len(result.owed) == 1 and KEY in result.owed[0].message
    elif not holds:
        assert not result.owed
    return [c.kwargs["skipped"] for c in reporter.step_finished.call_args_list]


def file(root, path=KEY, data=b"gone:x\n"):
    p = root / path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


def snapshot(path):
    return path.read_bytes(), path.stat().st_mode, path.stat().st_mtime_ns


@pytest.mark.parametrize("target", RELEASES[1:])
def test_every_target(tmp_path, target):
    root = tmp_path / "home"
    p = file(root, data=b"  pdf \r\n arxiv: first\r\n\n arxiv : last:x  \nretired:r\ngone:x\n")
    p.chmod(0o640)
    asset = file(root, "skills/.archive/retired/asset")
    lock = file(root, "skills/.hub/lock.json", b"{}")
    before = [snapshot(asset), snapshot(lock)]
    assert execute(root, target) == [False]
    i = RELEASES.index(target)
    expected = b"arxiv:last:x\npdf:\n" + (b"retired:r\n" if i >= RELEASES.index("0.21.6") else b"")
    assert p.read_bytes() == expected
    if harness.compare_modes():
        assert p.stat().st_mode & 0o777 == (0o600 if i < RELEASES.index("0.20.5") else 0o640)
    after = snapshot(p)
    assert execute(root, target) == [True]
    assert snapshot(p) == after and [snapshot(asset), snapshot(lock)] == before


@pytest.mark.parametrize(
    "target,expected", [("0.20.1", b"\n"), ("0.21.0", b"\n"), ("0.21.1", b""), ("1.0.2", b"")]
)
def test_empty(tmp_path, target, expected):
    p = file(tmp_path)
    execute(tmp_path, target)
    assert p.read_bytes() == expected
    assert execute(tmp_path, target) == [True]


@pytest.mark.parametrize("target", ["0.20.1", "0.20.6", "0.21.1", "1.0.2"])
def test_absent_opt_out_and_no_cosmetic_save(tmp_path, target):
    assert execute(tmp_path, target) == [True]
    assert not (tmp_path / "skills").exists()
    p = file(tmp_path, data=b"pdf \r\npdf:x\n")
    before = snapshot(p)
    assert execute(tmp_path, target) == [True] and snapshot(p) == before
    file(tmp_path, ".no-bundled-skills", b"")
    p.write_bytes(b"removed:x\n")
    before = snapshot(p)
    assert execute(tmp_path, target) == [True] and snapshot(p) == before


@pytest.mark.parametrize("target,expected", [("0.21.5", b""), ("0.21.6", b"pdf:x\r\n")])
def test_bom_windows(tmp_path, target, expected):
    p = file(tmp_path, data=b"\xef\xbb\xbfpdf:x\ngone:q")
    execute(tmp_path, target, windows=True)
    assert p.read_bytes() == expected


@pytest.mark.parametrize("target", ["0.21.6", "0.22.7", "1.0.2"])
def test_present(tmp_path, target):
    p = file(tmp_path, data=b"live:a\nfolder:b\nplain:c\nhidden:d\nchild:e\nswap:f\nloose:g\nlate:h\n")
    docs = {
        "folder": b"\xef\xbb\xbf---\r name: ''\r name: 'live'\r---",
        "plain": b"nothing",
        ".hub/hidden": b"",
        "plain/scripts/child": b"",
        ".hermes-dist/swap": b"",
        "scripts/loose": b"",
        "other": b"---\n" + b" " * 4000 + b"name: late",
        ".archive/z": b"---\nname: hidden\n---",
    }
    paths = [file(tmp_path, f"skills/{name}/SKILL.md", data) for name, data in docs.items()]
    paths.append(file(tmp_path, "skills/.archive/child"))
    before = list(map(snapshot, paths))
    execute(tmp_path, target)
    assert p.read_bytes() == b"live:a\nloose:g\nplain:c\n" + (b"swap:f\n" if target == "0.21.6" else b"")
    assert execute(tmp_path, target) == [True] and list(map(snapshot, paths)) == before


@pytest.mark.parametrize("cause", ["process", "local", "bad", "directory"])
def test_unproved(tmp_path, cause):
    p = file(tmp_path, data=b"\xff" if cause == "bad" else b"gone:x")
    if cause == "local":
        file(tmp_path, ".env", b"HERMES_BUNDLED_SKILLS=other\n")
    if cause == "directory":
        p.unlink()
        p.mkdir()
    before = p.stat()
    execute(tmp_path, override="other" if cause == "process" else None, debt=True)
    assert p.stat() == before


def test_levels_and_held_profile(tmp_path):
    p = file(tmp_path)
    before = snapshot(p)
    assert execute(tmp_path, "0.21.1", later=True) == [True] and snapshot(p) == before
    for name in ("alice", "bob"):
        profile = tmp_path / "profiles" / name
        file(profile, "config.yaml", b"{}")
        file(profile)
    held = tmp_path / "profiles/alice" / KEY
    original = snapshot(held)
    execute(tmp_path, holds=(api.Hold("test", lambda h: "held" if h.profile == "alice" else None),))
    assert snapshot(held) == original
    assert p.read_bytes() == (tmp_path / "profiles/bob" / KEY).read_bytes() == b""


@pytest.mark.parametrize("lineage", ["0.20.0", "fresh-0.20.0", "0.20.1"])
def test_later(tmp_path, lineage):
    for release in RELEASES[1:]:
        with TemporaryDirectory(dir=tmp_path) as dest:
            root = harness.stage(lineage, release, Path(dest))
            before = {p: snapshot(p) for p in root.rglob(".bundled_manifest")}
            assert execute(root, "0.20.1") == [True] * len(discover(root).homes)
            assert {p: snapshot(p) for p in root.rglob(".bundled_manifest")} == before


def test_failed_staging_discards_partial_output():
    home = Mock(spec=api.HomeView)
    home.chmod.side_effect = PermissionError
    ctx = Mock(spec=api.StepContext)
    state = PassState(
        "1.0.2", home, KEY, Memory(0o640, changed=True), ctx, replace(Machine.current(), platform=POSIX)
    )
    save({}, state, False)
    home.discard.assert_called_once_with(KEY)
    assert state.held and KEY in ctx.owe.call_args.args[1]


def test_windows_active_case(tmp_path):
    p = file(tmp_path)
    file(tmp_path, "skills/gone/skill.md", b"")
    assert execute(tmp_path, windows=True) == [True]
    assert p.read_bytes() == b"gone:x\n"


def test_recovery(tmp_path):
    p = file(tmp_path, data=b"pdf:x\ngone:q\n")
    sibling = file(tmp_path, "skills/other/SKILL.md")
    before = snapshot(sibling)
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            "from test_skills_stock import execute,Path,sys; execute(Path(sys.argv[1]))",
            str(tmp_path),
        ],
        cwd=Path(__file__).parent,
        capture_output=True,
        timeout=30,
        env={
            **os.environ,
            "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "golden"),
            "HERMES_UPGRADE_CRASH_IN_OP": "0",
        },
    )
    assert child.returncode == 70, child.stderr
    result = recover(discover(tmp_path), reporter=Mock(spec=api.Reporter))
    assert result and result.outcome == "completed"
    assert p.read_bytes() == b"pdf:x\n" and snapshot(sibling) == before
    assert execute(tmp_path) == [True]
