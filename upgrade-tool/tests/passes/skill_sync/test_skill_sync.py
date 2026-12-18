"""skill-sync through discovery, detection and the engine. Expectations come from the tagged code:
v2026.8.3 tools/skills_sync_client.py:954-1010 and v2026.9.7/v2026.9.24 :259-290 (json.dump/dumps
indent=2, sort_keys=True, ensure_ascii=False, no trailing newline; mkstemp 0600 on creation through
0.21.2, `0o666 & ~umask` from 0.21.3: v2026.9.14 utils.py:71-87,216-233)."""

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import harness
import pytest

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.detect.report import Datum
from hermes_upgrade.engine import api
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import recover, run
from hermes_upgrade.lib.writers import POSIX
from hermes_upgrade.passes import plan
from hermes_upgrade.passes.api import Registry
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.skill_sync import BINDING, VARIANTS

PASS = "skill-sync"
NEW = "skills/.sync_state"
OLD = "skills/.sync_manifest"
TARGETS = [t for t in RELEASES if PASS in plan.PLANS.get(t, {})]
PLANS = {r: {PASS: plan.PLANS[r][PASS]} for r in TARGETS}
UPGRADE = [harness.Owned(".upgrade"), harness.Owned(".upgrade/**")]


def execute(root, target="0.21.5", *, umask=0o027, later=None, holds=(), owed=0):
    machine = replace(Machine.current(), umask=umask, platform=POSIX, managed_file=lambda name: None)
    registry = Registry(PLANS, plan.PASSES, {PASS: replace(BINDING, machine=machine)}, VARIANTS)
    source = RELEASES[RELEASES.index(target) - 1]
    migration = api.Migration(source, target, registry.steps(target), holds=holds)
    reporter = Mock(spec=api.Reporter)
    installation = discover(root)
    evidence = detect(installation)
    if later:
        evidence = replace(evidence, data=(Datum("root", later, "known", "1.0.2", None, ()), *evidence.data))
    result = run(installation, [migration], reporter=reporter, evidence=evidence)
    assert len(result.owed) == owed, result.owed
    return [c.kwargs["skipped"] for c in reporter.step_finished.call_args_list], result.owed


def put(root: Path, rel: str, data: bytes) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


@pytest.fixture
def symlinks(tmp_path: Path) -> None:
    # Same probe as tests/preflight/conftest.py: a standard Windows user cannot create symlinks (SK09).
    if "symlinks" in os.environ.get("HERMES_UPGRADE_TEST_DISABLE", "").split(","):
        pytest.skip("symlinks disabled by test override")
    link = tmp_path / "probe-link"
    try:
        link.symlink_to("absent")
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"cannot create symlinks here: {exc}")
    link.unlink()


def snapshot(root: Path) -> dict:
    return {
        p.relative_to(root).as_posix(): (p.read_bytes(), p.stat().st_mode, p.stat().st_mtime_ns)
        for p in sorted(root.rglob("*"))
        if p.is_file() and ".upgrade" not in p.parts
    }


def expected(obj: dict) -> bytes:
    # read_sync_state setdefault()s / overlays {"head": None, "skills": {}}; write_sync_state dumps.
    merged = {"head": None, "skills": {}, **obj}
    return json.dumps(merged, indent=2, sort_keys=True, ensure_ascii=False).encode()


@pytest.mark.parametrize("target", TARGETS)
def test_every_target_carries_and_removes(tmp_path, target):
    put(tmp_path, OLD, b'{"other": 3, "head": "h", "skills": {"z": {"tree": "t"}}, "w": null}')
    sibling = put(tmp_path, "skills/.sync_device_id", b"dev")
    assert execute(tmp_path, target)[0] == [False]
    new = tmp_path / NEW
    assert new.read_bytes() == expected({"other": 3, "head": "h", "skills": {"z": {"tree": "t"}}, "w": None})
    assert not (tmp_path / OLD).exists() and sibling.read_bytes() == b"dev"
    if harness.compare_modes():
        modern = RELEASES.index(target) >= RELEASES.index("0.21.3")
        assert new.stat().st_mode & 0o777 == (0o640 if modern else 0o600)
    before = snapshot(tmp_path)
    assert execute(tmp_path, target)[0] == [True]
    assert snapshot(tmp_path) == before


def test_catalogue_fixture_defaults_and_non_ascii(tmp_path):
    put(tmp_path, OLD, '{"head": "h", "other": 3, "name": "żółw"}'.encode())
    execute(tmp_path, "0.20.1")
    text = (tmp_path / NEW).read_bytes()
    assert json.loads(text) == {"head": "h", "skills": {}, "other": 3, "name": "żółw"}
    assert "żółw".encode() in text and not text.endswith(b"\n")


@pytest.mark.parametrize("umask,mode", [(0o022, 0o644), (0o077, 0o600)])
def test_creation_mode_follows_umask_from_0_21_3(tmp_path, umask, mode):
    put(tmp_path, OLD, b"{}")
    execute(tmp_path, "0.21.3", umask=umask)
    if harness.compare_modes():
        assert (tmp_path / NEW).stat().st_mode & 0o777 == mode
    assert (tmp_path / NEW).read_bytes() == expected({})


@pytest.mark.parametrize(
    "legacy",
    [b"[]", b'"x"', b"null", b"{", b"", b"\xef\xbb\xbf{}", b"{} {}"],
    ids=["array", "string", "null", "truncated", "empty", "bom", "trailing"],
)
def test_no_conversion_leaves_both_alone(tmp_path, legacy):
    put(tmp_path, OLD, legacy)
    before = snapshot(tmp_path)
    assert execute(tmp_path, "0.21.0")[0] == [True]
    assert snapshot(tmp_path) == before and not (tmp_path / NEW).exists()


@pytest.mark.parametrize("present", [b"{not json", b'{"head": "kept"}', b""])
def test_present_destination_wins_even_malformed(tmp_path, present):
    put(tmp_path, OLD, b'{"head": "old"}')
    put(tmp_path, NEW, present)
    before = snapshot(tmp_path)
    assert execute(tmp_path, "0.20.4")[0] == [True]
    assert snapshot(tmp_path) == before


def test_legacy_directory_is_an_oserror(tmp_path):
    (tmp_path / OLD).mkdir(parents=True)
    assert execute(tmp_path, "0.20.4")[0] == [True]
    assert (tmp_path / OLD).is_dir() and not (tmp_path / NEW).exists()


def test_absent_skills_directory(tmp_path):
    assert execute(tmp_path, "0.20.1")[0] == [True]
    assert not (tmp_path / "skills").exists()


def test_undecodable_legacy_stops_and_keeps_bytes(tmp_path):
    put(tmp_path, OLD, b'{"head": "\xff"}')
    before = snapshot(tmp_path)
    skipped, owed = execute(tmp_path, "0.21.5", owed=1)
    assert skipped == [False] and "not UTF-8" in owed[0].message
    assert snapshot(tmp_path) == before and not (tmp_path / NEW).exists()


def test_unwritable_object_keeps_the_only_copy(tmp_path):
    # json.loads turns the escape into a lone surrogate; ensure_ascii=False cannot encode it.
    put(tmp_path, OLD, b'{"head": "\\udcff"}')
    before = snapshot(tmp_path)
    _, owed = execute(tmp_path, "0.21.5", owed=1)
    assert "cannot be written" in owed[0].message
    assert snapshot(tmp_path) == before and not (tmp_path / NEW).exists()


def test_dangling_destination_link_is_reported(tmp_path, symlinks):
    put(tmp_path, OLD, b"{}")
    (tmp_path / NEW).symlink_to("nowhere")
    _, owed = execute(tmp_path, "0.21.5", owed=1)
    assert "symlinked" in owed[0].message and (tmp_path / NEW).is_symlink()
    assert (tmp_path / OLD).read_bytes() == b"{}"


def test_profile_converted_held_sibling_untouched(tmp_path):
    put(tmp_path, OLD, b'{"head": "root"}')
    put(tmp_path, "profiles/a/" + OLD, b'{"head": "a"}')
    put(tmp_path, "profiles/b/" + OLD, b'{"head": "b"}')
    hold = api.Hold("test", lambda home: "held" if home.profile == "b" else None)
    held_before = snapshot(tmp_path / "profiles/b")
    execute(tmp_path, "0.20.6", holds=(hold,), owed=1)
    assert json.loads((tmp_path / NEW).read_bytes())["head"] == "root"
    assert json.loads((tmp_path / "profiles/a" / NEW).read_bytes())["head"] == "a"
    assert snapshot(tmp_path / "profiles/b") == held_before


@pytest.mark.parametrize("later", [NEW, OLD])
def test_later_evidence_vetoes(tmp_path, later):
    put(tmp_path, OLD, b"{}")
    before = snapshot(tmp_path)
    skipped, _ = execute(tmp_path, "0.21.5", later=later, owed=1 if later == OLD else 0)
    assert skipped == [later == NEW] and snapshot(tmp_path) == before


@pytest.mark.parametrize(
    "lineage,before,after", [p for t in TARGETS for p in harness.pass_pairs(PASS, t)]
)
def test_golden(tmp_path, lineage, before, after):
    # DRIVER.md calls read_sync_state at every target of the span; no seed carries a legacy file,
    # so every pair is a no-op pair (no positive witness): the hand-built tests above carry the proof.
    root = harness.stage(lineage, before, tmp_path)
    execute(root, after)
    harness.assert_rest_untouched(root, lineage, before, owned=UPGRADE)
    owned = [harness.Owned(NEW), harness.Owned(OLD), harness.Owned(f"profiles/*/{NEW}"),
             harness.Owned(f"profiles/*/{OLD}")]
    harness.assert_owned_matches(root, lineage, after, owned=owned)


@pytest.mark.parametrize("lineage", ["0.20.0", "fresh-0.20.0", "0.20.1"])
def test_later_stages_skip(tmp_path, lineage):
    # Every stage from the end of the span on (0.21.5..1.0.2): nothing to do, nothing changes.
    # (A legacy file planted into a later home is the injected-evidence case of test_later_evidence_vetoes:
    # detection does not date skills/.sync_state itself.)
    for release in RELEASES[RELEASES.index("0.21.5") :]:
        root = harness.stage(lineage, release, tmp_path / release)
        before = snapshot(root)
        skipped, _ = execute(root, "0.21.5")
        assert all(skipped) and snapshot(root) == before, release


def test_recovery_after_crash(tmp_path):
    put(tmp_path, OLD, b'{"head": "c"}')
    child = subprocess.run(
        [sys.executable, "-c", "from test_skill_sync import execute,Path,sys; execute(Path(sys.argv[1]))",
         str(tmp_path)],
        cwd=Path(__file__).parent,
        capture_output=True,
        timeout=60,
        env={
            **os.environ,
            "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "golden"),
            "HERMES_UPGRADE_CRASH_IN_OP": "0",
        },
    )
    assert child.returncode == 70, child.stderr
    result = recover(discover(tmp_path), reporter=Mock(spec=api.Reporter))
    assert result and result.outcome == "completed"
    assert (tmp_path / NEW).read_bytes() == expected({"head": "c"}) and not (tmp_path / OLD).exists()
    assert execute(tmp_path)[0] == [True]
