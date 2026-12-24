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


@pytest.mark.parametrize("profile_env", [b"HERMES_BUNDLED_SKILLS=\n", b"", None])
def test_process_override_reaches_every_home(tmp_path, profile_env):
    # SK02: each profile's sync is a child with the update process's environment and only a new
    # HERMES_HOME (v1.0.2 hermes_cli/update_cmd_maint.py:1076-1088, profiles.py:1458-1475); a profile's
    # own (empty) dotenv value cannot cancel the process override. Both manifests are kept.
    root_manifest = file(tmp_path, data=b"vanished:drop\n")
    profile = tmp_path / "profiles/p"
    profile_manifest = file(profile, data=b"vanished:drop\n")
    if profile_env is not None:
        file(profile, ".env", profile_env)
    reporter = Mock(spec=api.Reporter)
    machine = replace(Machine.current(), umask=0o027, platform=POSIX, managed_file=lambda name: None,
                      hermes_env=lambda name: "other-bundle" if name == "HERMES_BUNDLED_SKILLS" else None)
    reg = Registry(PLANS, plan.PASSES, {PASS: replace(BINDING, machine=machine)}, VARIANTS)
    installation = discover(tmp_path)
    result = run(installation, [api.Migration("1.0.1", "1.0.2", reg.steps("1.0.2"))], reporter=reporter,
                 evidence=detect(installation))
    assert sorted(o.home for o in result.owed) == ["profile:p", "root"]
    assert root_manifest.read_bytes() == profile_manifest.read_bytes() == b"vanished:drop\n"


@pytest.mark.parametrize("carrier", ["root", "p", "q"])
def test_override_in_any_home_reaches_every_home(tmp_path, carrier):
    # SK02 ruling (the review's sibling-launch witness): the launch home is unknown, so an override
    # bound only in one named profile's dotenv may be the update process's for every home. All three
    # manifests are kept and reported, not only the carrier's.
    homes = {"root": tmp_path, "p": tmp_path / "profiles/p", "q": tmp_path / "profiles/q"}
    manifests = [file(home, data=b"vanished:keep-until-inventory-known\n") for home in homes.values()]
    file(homes[carrier], ".env", b"HERMES_BUNDLED_SKILLS=selected-bundle\n")
    reporter = Mock(spec=api.Reporter)
    machine = replace(Machine.current(), umask=0o027, platform=POSIX, managed_file=lambda name: None,
                      hermes_env=lambda name: None)
    reg = Registry(PLANS, plan.PASSES, {PASS: replace(BINDING, machine=machine)}, VARIANTS)
    installation = discover(tmp_path)
    result = run(installation, [api.Migration("1.0.1", "1.0.2", reg.steps("1.0.2"))], reporter=reporter,
                 evidence=detect(installation))
    assert sorted(o.home for o in result.owed) == ["profile:p", "profile:q", "root"]
    assert all("H06" in o.message for o in result.owed)
    assert all(m.read_bytes() == b"vanished:keep-until-inventory-known\n" for m in manifests)


@pytest.mark.parametrize("target", ["1.0.0", "1.0.1", "1.0.2", "managed"])
def test_trailing_bare_key_follows_the_tag(tmp_path, target):
    # SK02 (review witness fix2_edges 1-4): `HERMES_BUNDLED_SKILLS=selected-bundle` then a bare key, in
    # the only carrier. From 1.0.1 the bare key keeps the value (v1.0.1 hermes_cli/dotenv_parser.py:
    # 84-105): both manifests are kept and reported. At 1.0.0 it is erased (env_loader.py:491-505).
    homes = (tmp_path, tmp_path / "profiles/p")
    manifests = [file(home, data=b"vanished:keep\n") for home in homes]
    data = b"HERMES_BUNDLED_SKILLS=selected-bundle\nHERMES_BUNDLED_SKILLS\n"
    admin = {".env": data} if target == "managed" else {}
    if target != "managed":
        file(homes[1], ".env", data)
    release = "1.0.2" if target == "managed" else target
    machine = replace(Machine.current(), umask=0o027, platform=POSIX, managed_file=admin.get,
                      hermes_env=lambda name: None)
    reg = Registry(PLANS, plan.PASSES, {PASS: replace(BINDING, machine=machine)}, VARIANTS)
    installation = discover(tmp_path)
    migration = api.Migration(RELEASES[RELEASES.index(release) - 1], release, reg.steps(release))
    result = run(installation, [migration], reporter=Mock(spec=api.Reporter), evidence=detect(installation))
    if target == "1.0.0":
        assert not result.owed and all(m.read_bytes() == b"" for m in manifests)
    else:
        assert sorted(o.home for o in result.owed) == ["profile:p", "root"]
        assert all("H06" in o.message for o in result.owed)
        assert all(m.read_bytes() == b"vanished:keep\n" for m in manifests)


def run_two_homes(tmp_path, target="1.0.2", *, override=None, managed=None):
    machine = replace(Machine.current(), umask=0o027, platform=POSIX, managed_file=(managed or {}).get,
                      hermes_env=lambda name: override if name == "HERMES_BUNDLED_SKILLS" else None)
    reg = Registry(PLANS, plan.PASSES, {PASS: replace(BINDING, machine=machine)}, VARIANTS)
    installation = discover(tmp_path)
    migration = api.Migration(RELEASES[RELEASES.index(target) - 1], target, reg.steps(target))
    result = run(installation, [migration], reporter=Mock(spec=api.Reporter), evidence=detect(installation))
    return sorted(o.home for o in result.owed if "H06" in o.message)


@pytest.mark.parametrize(("dotenv", "kept"), [
    (None, True),
    (b"OP_SERVICE_ACCOUNT_TOKEN=\n", True),
    (b"OP_SERVICE_ACCOUNT_TOKEN=set\n", False),
    (b"OP_SERVICE_ACCOUNT_TOKEN=\nHERMES_BUNDLED_SKILLS=\n", False),
], ids=["gate-unknown", "gate-open", "gate-closed", "dotenv-wins"])
def test_op_env_bundle_selection(tmp_path, dotenv, kept):
    # SK02 (review witness third_round_edges 3): `.op.env` loads after `.env`, fill-only, when the
    # process then has no OP_SERVICE_ACCOUNT_TOKEN (v1.0.2 hermes_cli/env_loader.py:1013-1025), and
    # the profile syncs inherit that environment (update_cmd_maint.py:1076-1088, profiles.py:1468-1475).
    # The selected inventory is unknown offline: kept and reported, never stripped.
    homes = (tmp_path, tmp_path / "profiles/p")
    manifests = [file(home, data=b"vanished:keep\n") for home in homes]
    for home in homes:
        file(home, ".op.env", b"HERMES_BUNDLED_SKILLS=selected-bundle\n")
        if dotenv is not None:
            file(home, ".env", dotenv)
    owed = run_two_homes(tmp_path)
    assert owed == (["profile:p", "root"] if kept else [])
    assert [m.read_bytes() for m in manifests] == [b"vanished:keep\n" if kept else b""] * 2


def test_managed_selection_interpolates_the_launch_layers(tmp_path):
    # SK02: the managed .env resolves against the launch's .env and `.op.env` output, in that order.
    # `.op.env` fills only: a name the tool cannot see in the process (not a HERMES_* switch) may
    # already be set there, so its value stays unknown and the manifests are kept.
    homes = (tmp_path, tmp_path / "profiles/p")
    manifests = [file(home, data=b"vanished:keep\n") for home in homes]
    for home in homes:
        file(home, ".env", b"OP_SERVICE_ACCOUNT_TOKEN=\nFIXTURE_BUNDLE=\n")
        file(home, ".op.env", b"HERMES_FIXTURE_BUNDLE=\nFIXTURE_OTHER=\n")
    cases = ((b"HERMES_FIXTURE_BUNDLE", False), (b"FIXTURE_BUNDLE", False), (b"FIXTURE_OTHER", True))
    for reference, kept in cases:
        managed = {".env": b"HERMES_BUNDLED_SKILLS=${" + reference + b"}\n"}
        assert run_two_homes(tmp_path, managed=managed) == (["profile:p", "root"] if kept else []), reference
        assert [m.read_bytes() for m in manifests] == [b"vanished:keep\n" if kept else b""] * 2
        for manifest in manifests:
            manifest.write_bytes(b"vanished:keep\n")
    for home in homes:
        file(home, ".op.env", b"HERMES_FIXTURE_BUNDLE=selected-bundle\n")
    managed = {".env": b"HERMES_BUNDLED_SKILLS=${HERMES_FIXTURE_BUNDLE}\n"}
    assert run_two_homes(tmp_path, managed=managed) == ["profile:p", "root"]
    assert [m.read_bytes() for m in manifests] == [b"vanished:keep\n"] * 2


@pytest.mark.parametrize(("target", "name", "kept"), [
    ("0.23.1", b"HERMES_HOME", True), ("0.23.2", b"HERMES_HOME", False),
    ("0.23.2", b"HERMES_MANAGED_DIR", False),
    ("0.23.4", b"HERMES_INSTALL_STATE_DIR", True), ("0.23.5", b"HERMES_INSTALL_STATE_DIR", False),
    ("1.0.0", b"HERMES_POOL_CLAIM_SECRET", True), ("1.0.1", b"HERMES_POOL_CLAIM_SECRET", False),
])
def test_launch_only_names_are_not_published(tmp_path, target, name, kept):
    # SK02-PUBLISH: the target's loader refuses to publish its launch-only names from a dotenv layer
    # (`LAUNCH_ONLY_ENV_KEYS`: none before 0.23.2; + GATEWAY_STATUS_REPORT_URL 0.23.4,
    # + HERMES_INSTALL_STATE_DIR 0.23.5, + HERMES_POOL_CLAIM_SECRET 1.0.1; v1.0.2 hermes_constants.py:
    # 1094-1102, hermes_cli/env_loader.py:634-640). A refused name keeps the launch's own (here unset)
    # value, so the managed `${NAME:-}` takes the default (stock); a published one selects a bundle.
    homes = (tmp_path, tmp_path / "profiles/p")
    manifests = [file(home, data=b"vanished:keep\n") for home in homes]
    for home in homes:
        file(home, ".env", name + b"=selected-bundle\n")
    managed = {".env": b"HERMES_BUNDLED_SKILLS=${" + name + b":-}\n"}
    assert run_two_homes(tmp_path, target, managed=managed) == (["profile:p", "root"] if kept else [])
    assert [m.read_bytes() for m in manifests] == [b"vanished:keep\n" if kept else b""] * 2


@pytest.mark.parametrize(("target", "marker", "kept"), [
    ("1.0.2", False, False), ("1.0.2", True, True), ("0.23.4", True, True), ("0.23.3", True, False),
])
def test_run_elsewhere_launch_has_no_home_layers(tmp_path, target, marker, kept):
    # From 0.23.4 a home whose profile a plugin runs elsewhere loads neither home layer
    # (v1.0.2 hermes_cli/env_loader.py:727-763); the process override then applies to every home.
    homes = (tmp_path, tmp_path / "profiles/p")
    manifests = [file(home, data=b"vanished:keep\n") for home in homes]
    for home in homes:
        file(home, ".env", b"HERMES_BUNDLED_SKILLS=\n")
    if marker:
        (tmp_path / "profiles_run_elsewhere").mkdir()
    assert run_two_homes(tmp_path, target, override="other") == (["profile:p", "root"] if kept else [])
    assert all((m.read_bytes() == b"vanished:keep\n") == kept for m in manifests)


def test_folded_keys_apply_in_mapping_order(tmp_path):
    # Windows folds dotenv keys onto one variable. The tag applies its resolved mapping in insertion
    # order (v1.0.2 hermes_cli/env_loader.py:634-650): `hermes_bundled_skills` keeps its first
    # position, so the later uppercase blank selection is applied last and selects the stock bundle.
    file(tmp_path, ".env", b"hermes_bundled_skills=other\nHERMES_BUNDLED_SKILLS=\n"
         b"hermes_bundled_skills=other\n")
    manifest = file(tmp_path / "profiles/p", data=b"vanished:drop\n")
    assert execute(tmp_path, windows=True) == [True, False]
    assert manifest.read_bytes() == b""


@pytest.mark.parametrize("value", [b"' '", b""], ids=["blank", "empty"])
def test_blank_skills_selector_is_stock(tmp_path, value):
    # v1.0.2 hermes_constants.py:691-708 strips the selector: a blank value in a home's dotenv selects
    # the stock bundle; the cleanup proceeds in every home.
    file(tmp_path, ".env", b"HERMES_BUNDLED_SKILLS=" + value + b"\n")
    manifest = file(tmp_path / "profiles/p", data=b"vanished:drop\n")
    assert execute(tmp_path) == [True, False]  # root: no manifest; the profile's is cleaned
    assert manifest.read_bytes() == b""


def test_root_dotenv_override_reaches_profiles(tmp_path):
    # The launch home's dotenv is applied to the update process; the root's may be that home.
    file(tmp_path, ".env", b"HERMES_BUNDLED_SKILLS=other\n")
    file(tmp_path)
    profile_manifest = file(tmp_path / "profiles/p")
    reporter = Mock(spec=api.Reporter)
    machine = replace(Machine.current(), umask=0o027, platform=POSIX, managed_file=lambda name: None,
                      hermes_env=lambda name: None)
    reg = Registry(PLANS, plan.PASSES, {PASS: replace(BINDING, machine=machine)}, VARIANTS)
    installation = discover(tmp_path)
    result = run(installation, [api.Migration("1.0.1", "1.0.2", reg.steps("1.0.2"))], reporter=reporter,
                 evidence=detect(installation))
    assert len(result.owed) == 2 and profile_manifest.read_bytes() == b"gone:x\n"


@pytest.mark.skipif(os.name == "nt", reason="a backslash is a separator in Windows file names")
def test_unaddressable_skill_folder_keeps_the_manifest(tmp_path):
    # SK06: a legal POSIX folder name the engine cannot address may declare any skill name
    # (v1.0.2 tools/skills_sync.py:90-100,441-449 scans it); keep the manifest and report, no rollback.
    p = file(tmp_path, data=b"vanished:drop\n")
    file(tmp_path, "skills/dir\\name/SKILL.md", b"---\nname: unrelated\n---\n")
    assert execute(tmp_path, debt=True) == [False]
    assert p.read_bytes() == b"vanished:drop\n"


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


def test_failed_staging_undoes_partial_output():
    home = Mock(spec=api.HomeView)
    home.chmod.side_effect = PermissionError
    ctx = Mock(spec=api.StepContext)
    state = PassState(
        "1.0.2", home, KEY, Memory(0o640, changed=True), ctx, replace(Machine.current(), platform=POSIX)
    )
    save({}, state, False)
    home.savepoint.assert_called_once_with(KEY)
    home.savepoint.return_value.assert_called_once_with()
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
