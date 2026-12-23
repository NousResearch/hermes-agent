"""Levels: data already at a later stage is left alone by every earlier target (docs/ROUTINES.md).

Three lineages at their 1.0.2 stage (a fresh install and two rich lineages seeded at 0.20.0 and
0.22.0), every target in each pass's span below the stage's detected floor (the newest level the
detector proves for any of the installation's data: the installation is at least that new): every
step is skipped and no byte, mode or time moves. At or above the floor nothing proves the data
newer than the target, and a pass may do what that target's start does (e.g. the first-install
latch on a fresh install that has no config.yaml).

The same holds for the intermediate stages of the three lineages (``STAGES``): their own floor is
lower, so the targets below it are the ones that must skip (HI-13). And with the evidence of the
later level withdrawn (``no_later_evidence``), a pass meeting an input it does not support (its
datum in a shape no release writes) never changes that input and never leaves a partial result:
it skips, reports locally, or the migration is refused as a whole.
"""

import dataclasses
import shutil

import harness
import home_common
import pytest
from home_common import MODULES, apply

from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import UpgradeError
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.versions import index_of
from hermes_upgrade.passes import plan

LINEAGES = ("fresh-1.0.2", "0.20.0", "0.22.0")
# Intermediate (below 1.0.2) stages of three lineages: each era of the home passes' spans.
STAGES = (("0.20.0", "0.21.0"), ("0.20.0", "0.21.6"), ("0.20.0", "0.22.5"), ("0.20.0", "0.23.4"),
          ("0.22.0", "0.22.6"), ("fresh-0.21.0", "0.22.0"), ("fresh-0.21.0", "0.23.6"))


def snapshot(root):
    return {p: (p.read_bytes() if p.is_file() else None, p.lstat().st_mtime_ns, p.lstat().st_mode)
            for p in sorted(root.rglob("*")) if ".upgrade" not in p.parts}


def span(pass_id: str) -> list[str]:
    return [t for t, passes in plan.PLANS.items() if pass_id in passes]


@pytest.mark.parametrize("lineage", LINEAGES)
@pytest.mark.parametrize("pass_id", sorted(MODULES))
def test_later_stage_is_left_alone_at_every_target(tmp_path, pass_id, lineage):
    root = harness.stage(lineage, "1.0.2", tmp_path)
    before = snapshot(root)
    floor = detect(discover(root)).floor
    assert floor is not None
    targets = [t for t in span(pass_id) if index_of(t) < index_of(floor)]
    for target in targets:
        skipped, owed = apply(root, target, pass_id, owed_ok=True)
        assert set(skipped) == {True}, (target, skipped)
        assert not [o for o in owed if o.kind in ("held", "damaged")], (target, owed)
    assert snapshot(root) == before


@pytest.mark.parametrize("lineage,stage", STAGES)
@pytest.mark.parametrize("pass_id", sorted(MODULES))
def test_intermediate_stage_is_left_alone_below_its_floor(tmp_path, pass_id, lineage, stage):
    # Every target in the span below the archive's own floor (lower than the 1.0.2 stage's).
    root = harness.stage(lineage, stage, tmp_path)
    before = snapshot(root)
    floor = detect(discover(root)).floor
    assert floor is not None and index_of(floor) <= index_of(stage)
    for target in [t for t in span(pass_id) if index_of(t) < index_of(floor)]:
        skipped, owed = apply(root, target, pass_id, owed_ok=True)
        assert set(skipped) == {True}, (target, skipped)
        assert not [o for o in owed if o.kind in ("held", "damaged")], (target, owed)
    assert snapshot(root) == before


# Per pass: a path of its datum (or of the tree it creates) given a shape no release writes.
UNSUPPORTED = {
    "home-ensure": ("sessions", "file"),
    "stock-persona": ("SOUL.md", "dir"),
    "dotenv-start": (".env", "dir"),
    "seed-profile-env": ("profiles/coder/.env", "dir"),
    "boot-record": ("installs", "file"),
    "install-identity": ("install_id", "dir"),
    "setup-adopt": ("profiles/hermes-setup/profile.yaml", "dir"),
    "returning-user": ("config.yaml", "dir"),
    "welcome-guest": ("config.yaml", "dir"),
}


@pytest.fixture
def no_later_evidence(monkeypatch):
    """Detection without any dated datum: nothing proves the data later than a target."""
    real = home_common.detect

    def blind(installation):
        found = real(installation)
        changes = {f.name: () for f in dataclasses.fields(found)
                   if f.name in ("data", "below_floor", "too_new")}
        return dataclasses.replace(found, floor=None, **changes)

    monkeypatch.setattr(home_common, "detect", blind)


def state(path):
    entries = [path, *sorted(path.rglob("*"))] if path.is_dir() and not path.is_symlink() else [path]
    return {p: (p.read_bytes() if p.is_file() else None, p.lstat().st_mtime_ns, p.lstat().st_mode)
            for p in entries if p.exists(follow_symlinks=False)}


def plant(root, rel: str, shape: str):
    path = root / rel
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    elif path.exists(follow_symlinks=False):
        path.unlink()
    path.parent.mkdir(parents=True, exist_ok=True)
    if shape == "dir":
        path.mkdir()
        (path / "kept").write_bytes(b"a later shape\n")
    else:
        path.write_bytes(b"a later shape\n")
    return state(path)


@pytest.mark.parametrize("pass_id", sorted(MODULES))
def test_unsupported_input_without_later_evidence_is_never_changed(tmp_path, pass_id,
                                                                   no_later_evidence):
    rel, shape = UNSUPPORTED[pass_id]
    targets = span(pass_id)
    for target in dict.fromkeys((targets[0], targets[-1])):
        root = harness.stage("0.20.0", "1.0.2", tmp_path / target)
        if pass_id == "seed-profile-env":
            (root / "profiles/coder").mkdir(parents=True, exist_ok=True)
            (root / "profiles/coder/config.yaml").write_text("model: x\n")
        planted = plant(root, rel, shape)
        assert detect(discover(root)).floor is not None  # the real detector dates the stage
        assert home_common.detect(discover(root)).floor is None  # the fixture withdraws that
        try:
            skipped, _ = apply(root, target, pass_id, owed_ok=True)
        except UpgradeError:
            pass  # refused as a whole: rolled back or never committed
        else:
            assert skipped, target
        assert state(root / rel) == planted, (pass_id, target)
